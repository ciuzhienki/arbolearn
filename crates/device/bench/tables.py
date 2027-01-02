"""Compare the native Rust wheel and JAX with resident models and full host results.

Use PYTHONPATH=research/jax:examples/accelerator:crates/bench/compare/python from the repository.
Use --native-only to check each table against a separate Rust model built from Python rules, without JAX or arbolearn_jax.
"""

import argparse
import statistics
from functools import partial
from pathlib import Path

import numpy as np
import take_away
from _timing import check, compare_calls, milliseconds, rust_call
from arbolearn_native import Prediction, Recurrent, Table, Transition
from device_oracle import predict, recurrent
from oracle_data import parse_reference


def callback_rows(states):
    """Serve the recorded transitions through live Python callbacks."""

    def predict(i):
        row = states[i]
        priors = [
            p if ok else None for p, ok in zip(row["priors"], row["legal"], strict=True)
        ]
        return Prediction(
            i, row["player"], row["value"], priors, row.get("chance", False)
        )

    def expand(batch):
        for request in batch:
            row, a = states[request.state], request.action
            yield Transition(
                predict(row["child"][a]), row["reward"][a], row["discount"][a]
            )

    return Recurrent(
        [predict(i) for i in range(len(states))], expand, chance=True, key=int
    )


def compare(
    name, states, roots, options, reference, args, *, engine="JAX", **model_options
):
    build, table = milliseconds(lambda: Table(states, cuda=args.cuda, **model_options))
    calls = [("Rust", rust_call(table, roots, options))]
    if args.workers > 1:
        model = Table(states, workers=args.workers, **model_options)
        calls.append((f"Rust x{args.workers}", rust_call(model, roots, options)))
    calls.append((engine, reference))
    baseline = compare_calls(name, calls, build, args.repeat)
    if args.compare_f32:
        for compensated, label in ((False, "Rust"), (True, "Rust compensated")):
            single = table.to_f32(compensated=compensated)
            measure_precision(
                label, rust_call(single, roots, options), baseline, args.repeat
            )
    return baseline


def measure_precision(engine, run, baseline, repeat):
    result = run()
    elapsed = []
    for _ in range(repeat):
        duration, actual = milliseconds(run)
        elapsed.append(duration)
        check(result, actual)
    print(
        f"{engine} f32 {statistics.median(elapsed):.3f} ms versus f64 on {len(result.action)} roots, "
        f"{np.count_nonzero(result.action != baseline.action)} different actions, "
        f"{np.count_nonzero(result.visits != baseline.visits)} different visit counts, "
        f"max value difference {np.max(np.abs(result.value - baseline.value)):.8g}",
        flush=True,
    )
    return result


def compare_tables(name, states, roots, options, args):
    if args.native_only:
        call = rust_call(callback_rows(states), roots, options)
        compare(name, states, roots, options, call, args, engine="Rust CPU callback")
        return

    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search

    columns = {
        field: jnp.asarray([row[field] for row in states]) for field in states[0]
    }
    params = dict(columns)
    for field in ("child", "player"):
        params[field] = params[field].astype(jnp.int32)
    for field in ("value", "priors", "reward", "discount"):
        params[field] = params[field].astype(jnp.float64)
    inputs = predict(params, jnp.array(roots, dtype=jnp.int32))
    kwargs = dict(options)
    if "exclude" in options:
        kwargs["exclude"] = jnp.asarray(options["exclude"])
    if "row_budgets" in options:
        kwargs["row_budgets"] = jnp.asarray(options["row_budgets"], dtype=jnp.int32)
    key = jax.random.key(1)
    jax.block_until_ready((params, inputs, key, kwargs))

    def reference():
        return jax.device_get(search(inputs, params, key, recurrent, **kwargs))

    compare(name, states, roots, options, reference, args)


def compare_example(args, batch, options):
    roots = [2 * (8 + i % 8) for i in range(batch)]
    network = {
        "features": take_away.features() if args.weights else None,
        "weights": args.weights,
    }
    if args.native_only:
        # Enumerate the Python rules on the CPU, independently of the listed states.
        rules = take_away.callback_model(
            [(8 + i, 0) for i in range(8)], weights=args.weights
        ).materialize(max_states=32)
        compare(
            f"take-away ({'trained' if args.weights else 'rules'}, f64)",
            list(take_away.states()),
            roots,
            options,
            rust_call(rules, [i % 8 for i in range(batch)], options),
            args,
            engine="Rust CPU materialized",
            **network,
        )
        return

    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search

    stones = 8 + jnp.arange(batch, dtype=jnp.int32) % 8
    player = jnp.zeros(batch, jnp.int32)
    params = take_away.jax_params(args.weights, double=True)
    inputs = take_away.predict(stones, player, double=True, params=params)
    play = partial(take_away.play, double=True)
    key = jax.random.key(0)
    kwargs = dict(options)
    if "row_budgets" in options:
        kwargs["row_budgets"] = jnp.asarray(options["row_budgets"], dtype=jnp.int32)
    jax.block_until_ready((inputs, key, kwargs, params))

    def reference():
        return jax.device_get(search(inputs, params, key, play, **kwargs))

    baseline = compare(
        "take-away (trained recurrent, both f64)"
        if args.weights
        else "take-away (JAX recurrent, both f64)",
        list(take_away.states()),
        roots,
        options,
        reference,
        args,
        **network,
    )
    if args.compare_f32:
        single_params = take_away.jax_params(args.weights, double=False)
        single = take_away.predict(stones, player, params=single_params)
        jax.block_until_ready((single, single_params))

        def single_precision():
            return jax.device_get(
                search(single, single_params, key, take_away.play, **kwargs)
            )

        measure_precision("JAX", single_precision, baseline, args.repeat)


def run_cases(args, cli):
    if args.reference:
        states, counts, cases = parse_reference(args.reference.read_text())
        masked = next((c for c in cases if c.get("masked") and c.get("variable")), None)
        if counts is None or masked is None:
            cli.error("export a version 3 reference")
        for batch in (32, 256, 1024):
            roots = [2 * (8 + i % 8) for i in range(batch)]
            compare_tables(
                "take-away (both f64)",
                list(take_away.states()),
                roots,
                {"budget": 128},
                args,
            )
        for copies in (1, 8):
            roots = list(range(len(states))) * copies
            compare_tables("chance (both f64)", states, roots, {"budget": 37}, args)
            compare_tables(
                "chance, mixed budgets and masks (both f64)",
                states,
                roots,
                {
                    "budget": 37,
                    "row_budgets": counts * copies,
                    "exclude": masked["exclude"] * copies,
                    "candidates": None,
                },
                args,
            )
    for batch in (32, 256, 1024):
        compare_example(args, batch, {"budget": 128})
    compare_example(args, 129, {"budget": 128, "row_budgets": list(range(129))})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, help="add the finite reference cases")
    cli.add_argument(
        "--weights", type=Path, help="apply a Burn export to the take-away recurrence"
    )
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--repeat", type=int, default=7)
    cli.add_argument(
        "--workers", type=int, default=1, help="also time a parallel CPU batch"
    )
    cli.add_argument(
        "--compare-f32",
        action="store_true",
        help="also run single-precision searches and report differences from the f64 baseline",
    )
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="check against Python rules in Rust without loading JAX",
    )
    args = cli.parse_args()
    if args.repeat < 1 or args.repeat % 2 == 0:
        cli.error("use a positive odd number of repetitions")
    if args.workers < 1 or (args.cuda is not None and args.workers > 1):
        cli.error("use positive workers on CPU and one on CUDA")
    args.weights = take_away.load_weights(args.weights)
    if args.native_only:
        name = "CPU" if args.cuda is None else f"CUDA {args.cuda}"
        print(f"Rust {name} against Python rules, median of {args.repeat}", flush=True)
        run_cases(args, cli)
        return

    import jax

    jax.config.update("jax_enable_x64", True)
    platform = "cpu" if args.cuda is None else "gpu"
    device = jax.devices(platform)[args.cuda or 0]
    print(
        f"JAX {jax.__version__} on {device.device_kind}, median of {args.repeat}",
        flush=True,
    )
    with jax.default_device(device):
        run_cases(args, cli)


if __name__ == "__main__":
    main()
