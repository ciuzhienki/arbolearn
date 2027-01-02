"""Check a device backend against Rust ModelSearch using the same transition table."""

import argparse
import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

from oracle_data import parse_reference, root_support


def predict(table, state):
    from arbolearn_jax import Prediction

    chance = table.get("chance")
    return Prediction(
        state,
        table["player"][state],
        table["value"][state],
        table["legal"][state],
        table["priors"][state],
        chance[state] if chance is not None else None,
    )


def recurrent(table, key, state, action):
    from arbolearn_jax import Transition

    del key
    index = state, action
    return Transition(
        predict(table, table["child"][index]),
        table["reward"][index],
        table["discount"][index],
    )


def complete_q(root, row, excluded, stochastic, *, uniform=False):
    """Combine visited Q values under the independent reference policy."""
    legal = root_support(root, excluded, stochastic)
    prior = [p if ok else 0.0 for p, ok in zip(root["priors"], legal, strict=True)]
    if uniform or not any(prior):
        prior = list(map(float, legal))
    visits = row["visits"]
    n = sum(visits)
    weights = [p if v else 0.0 for p, v in zip(prior, visits, strict=True)]
    mass = sum(weights)
    mixed = list(root["value"])
    if mass:
        for player, initial in enumerate(root["value"]):
            average = (
                sum(p * q[player] for p, q in zip(weights, row["qvalues"], strict=True))
                / mass
            )
            mixed[player] = (initial + n * average) / (1 + n)
    result = []
    for ok, count, q in zip(legal, visits, row["qvalues"], strict=True):
        if not ok:
            result.append([0.0] * len(mixed))
        else:
            result.append(q if count else mixed)
    return result


def _matches(actual, expected):
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_matches(a, b) for a, b in zip(actual, expected, strict=True))
        )
    return math.isclose(actual, expected, abs_tol=2e-6, rel_tol=0)


def check(result, states, case):
    exclusions = case.get("exclude")
    for field in ("action", "visits", "value", "improved", "policy_value", "qvalues"):
        column = getattr(result, field)
        actual = column.tolist() if hasattr(column, "tolist") else column
        for i, (got, root, row) in enumerate(
            zip(actual, states, case["results"], strict=True)
        ):
            want = row[field]
            if field == "policy_value" and want is None:
                want = root["value"]
            if field == "qvalues":
                mask = exclusions[i] if exclusions is not None else None
                options = case["options"]
                uniform = (
                    options["rule"] == "uct"
                    and options["candidates"] == 0
                    and not (case["stochastic"] and root.get("chance", False))
                )
                want = complete_q(root, row, mask, case["stochastic"], uniform=uniform)
            ok = got == want if field in ("action", "visits") else _matches(got, want)
            if not ok:
                raise AssertionError(f"{field} at root {i}, expected {want}, got {got}")


def _jax(states):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search

    jax.config.update("jax_enable_x64", True)
    table = {field: jnp.asarray([row[field] for row in states]) for field in states[0]}
    start = jnp.arange(len(states), dtype=table["child"].dtype)

    def run(stochastic, budgets, exclude, options):
        params = dict(table)
        if not stochastic:
            del params["chance"]
        result = search(
            predict(params, start),
            params,
            jax.random.key(1),
            recurrent,
            row_budgets=jnp.asarray(budgets, jnp.int32)
            if budgets is not None
            else None,
            exclude=jnp.asarray(exclude) if exclude is not None else None,
            **options,
        )
        return jax.device_get(result)

    return run, f"JAX on {jax.devices()[0].device_kind}"


def _native(states, cuda):
    from arbolearn_native import Table

    start = list(range(len(states)))
    tables = {
        False: Table((dict(row, chance=False) for row in states), cuda=cuda),
        True: Table(states, cuda=cuda),
    }

    def run(stochastic, budgets, exclude, options):
        return tables[stochastic].search(
            start, row_budgets=budgets, exclude=exclude, **options
        )

    return run, "native CPU" if cuda is None else f"native CUDA {cuda}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--reference",
        type=Path,
        help="JSON lines exported by the Rust device_oracle example",
    )
    cli.add_argument(
        "--backend",
        choices=("auto", "jax", "native"),
        default="auto",
        help="prefer the installed Rust extension, otherwise use JAX",
    )
    cli.add_argument("--cuda", type=int, help="CUDA index for the native backend")
    args = cli.parse_args()
    if args.backend == "auto":
        args.backend = "native" if find_spec("arbolearn_native") is not None else "jax"
    if args.backend == "jax" and args.cuda is not None:
        cli.error("--cuda requires --backend native")
    if args.reference is None:
        source = subprocess.check_output(
            ["cargo", "run", "--quiet", "--example", "device_oracle"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        )
    else:
        source = args.reference.read_text()
    states, budgets, cases = parse_reference(source)
    run, name = _jax(states) if args.backend == "jax" else _native(states, args.cuda)
    count = 0
    for case in cases:
        variable = case.get("variable", False)
        exclude = case.get("exclude")
        result = run(
            case["stochastic"], budgets if variable else None, exclude, case["options"]
        )
        try:
            check(result, states, case)
        except AssertionError as error:
            raise AssertionError(
                f"variable={variable}, masked={exclude is not None}, stochastic={case['stochastic']}, {case['options']}\n{error}"
            ) from error
        count += len(states)
    print(f"{count} searches matched Rust on {name}")


if __name__ == "__main__":
    main()
