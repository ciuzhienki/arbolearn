"""Time changing four interior rules on identical visited trees.

Use --native-only to check reports and targets against a NumPy callback without JAX.
"""

import argparse
import statistics

import numpy as np
from _timing import check, milliseconds, planning_reference, rust_call
from affine import coefficients, formula, formula_model, inputs, prediction
from arbolearn_native import Affine

RULES = ({}, {"use_visits": True}, {"epsilon": 0.25}, {"temperature": 0.75})


def jax_reference(states, head, options):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import Prediction, search

    root = prediction(jnp, Prediction, jnp.asarray(head), jnp.asarray(states))
    key = jax.random.key(0)
    jax.block_until_ready((root, key))

    def reference():
        return jax.device_get(search(root, None, key, formula, **options))

    return reference


def compare(batch, budget, args):
    params = coefficients()
    states = inputs(batch)
    slots = list(range(batch))
    workers = args.workers if args.cuda is None else 1
    model = Affine(states, *params, workers=workers, cuda=args.cuda)
    options = {"budget": budget, "max_depth": 24}
    if args.native_only:
        engine = "NumPy"
        oracle = formula_model(states, params[2])
        reference = rust_call(oracle, slots, options)
    else:
        engine = "JAX"
        reference = jax_reference(states, params[2], options)

    def ordinary():
        return model.search(slots, arrays=True, **options)

    def build():
        return model.search(slots, retain_tree=True, **options)

    def retained():
        return build().result(arrays=True)

    def targets(trees, rule):
        return trees.revalue(**rule).targets(
            temperature=0.5, arrays=True, workers=workers
        )

    def rebuild():
        return [targets(build(), rule) for rule in RULES]

    def once():
        new = build()
        return [targets(new, rule) for rule in RULES]

    # All six search fields are comparable across engines. The JAX example returns only root results, so measure the tree operation separately.
    report = reference()
    check(report, ordinary(), atol=1e-12)
    trees = build()
    check(report, trees.result(arrays=True), atol=1e-12)

    def reuse():
        return [targets(trees, rule) for rule in RULES]

    expected = rebuild()
    if args.native_only:
        # Replay every rule on trees expanded by the callback. The root softmax is continuous in the scores, so rounding cannot flip a tie.
        replay = oracle.search(slots, retain_tree=True, **options)
        for rule, actual in zip(RULES, expected, strict=True):
            for x, y in zip(targets(replay, rule), actual, strict=True):
                np.testing.assert_allclose(
                    x, y, atol=1e-12, rtol=0, equal_nan=False, err_msg=str(rule)
                )

    def verify(actual):
        for old, new in zip(expected, actual, strict=True):
            for x, y in zip(old, new, strict=True):
                np.testing.assert_array_equal(x, y)

    def results(actual):
        check(report, actual, atol=1e-12)

    calls = [
        (engine, reference, results),
        ("ordinary", ordinary, results),
        ("retain", retained, results),
        ("four-searches", rebuild, verify),
        ("one-search", once, verify),
        ("reuse", reuse, verify),
    ]
    times = {name: [] for name, _, _ in calls}
    # One extra round warms every combination including the transfer to the host.
    for turn in range(args.repeat + 1):
        for name, run, validate in calls:
            elapsed, actual = milliseconds(run)
            validate(actual)
            if turn:
                times[name].append(elapsed)
        calls.append(calls.pop(0))
    times = {name: statistics.median(ms) for name, ms in times.items()}
    prices = ", ".join(f"{name} {ms:.3f}" for name, ms in times.items())
    print(
        f"forest batch={batch} visits={budget} tree_bytes={trees.tree_bytes} "
        f"median ms {prices}, speedup {times['four-searches'] / times['one-search']:.2f}x",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, nargs="+", default=[1, 128, 2048])
    cli.add_argument("--budget", type=int, nargs="+", default=[32, 128])
    cli.add_argument("--repeat", type=int, default=9)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--cuda", type=int)
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="use a NumPy callback as the reference without loading JAX",
    )
    args = cli.parse_args()
    if min(*args.batch, *args.budget, args.repeat, args.workers) < 1:
        cli.error("supply positive counts")
    if max(args.batch) > 2**27:
        cli.error("use at most 2**27 roots for distinct paths at depth 24")
    if args.native_only:
        print("forest f64, Rust only, reference from NumPy formulas, rules", RULES)
    with planning_reference(args):
        for batch in args.batch:
            for budget in args.budget:
                compare(batch, budget, args)


if __name__ == "__main__":
    main()
