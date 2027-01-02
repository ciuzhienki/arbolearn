"""Check partial chance backups against a cyclic control problem with a known optimum.

Use the native release wheel and NumPy. With --jax also set
PYTHONPATH=research/jax:crates/bench/compare/python for a comparison of the original search reports.
"""

import argparse
import statistics
from functools import partial

import numpy as np
from _timing import check, compare_calls, milliseconds, rust_call
from arbolearn_native import Table

RULES = {
    "observed": {},
    "chance": {"complete_chance": True},
    "decision": {"keep_prediction": True},
    "both": {"complete_chance": True, "keep_prediction": True},
}
GAMMA = 0.875
TOLERANCE = 1e-11


def task(rows, width, error):
    """Three moves per state. Each leads to its own afterstate with unequal outcome weights."""
    rng = np.random.default_rng(187 + width)
    q = rng.uniform(-1.0, 1.0, (rows, 3))
    optimal = q.max(1)
    prediction = optimal + error * rng.uniform(-1.0, 1.0, rows)
    shape = (4 * rows, width)
    child = np.zeros(shape, dtype=np.int32)
    child[:rows, :3] = np.arange(rows, 4 * rows).reshape(rows, 3)
    successor = rng.integers(0, rows, (3 * rows, width))
    child[rows:] = successor
    priors = np.ones(shape)
    priors[:rows, 3:] = 0.0
    # Shuffle a dyadic distribution independently at each afterstate.
    probs = np.tile([4, 1, 2, 1], width // 4) / (2 * width)
    probs = probs[rng.random(successor.shape).argsort(1)]
    priors[rows:] = probs
    noise = rng.uniform(-2.0, 2.0, successor.shape)
    noise -= (probs * noise).sum(1, keepdims=True)
    # For the optimal continuation each action returns Q plus zero-mean noise.
    reward = np.zeros(shape)
    reward[rows:] = q.reshape(-1, 1) + noise - GAMMA * optimal[successor]
    after = (probs * (reward[rows:] + GAMMA * prediction[successor])).sum(1)
    discount = np.ones(shape)
    discount[rows:] = GAMMA
    return {
        "player": np.zeros(len(child), dtype=np.int32),
        "value": np.concatenate([prediction, after])[:, None],
        "chance": np.arange(len(child)) >= rows,
        "legal": priors > 0,
        "priors": priors,
        "child": child,
        "reward": reward[..., None],
        "discount": discount,
    }, q


def original(data, roots, table, build, options, repeat):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search
    from device_oracle import predict, recurrent

    params = {name: jnp.asarray(x) for name, x in data.items()}
    first = predict(params, jnp.asarray(roots))
    key = jax.random.key(0)
    jax.block_until_ready((first, params, key))

    def reference():
        return jax.device_get(search(first, params, key, recurrent, **options))

    calls = [("Rust", rust_call(table, roots, options)), ("JAX", reference)]
    return compare_calls("original", calls, build, repeat, atol=TOLERANCE)


def revalue(trees, q, error, repeat):
    def read(label):
        return trees.targets(interior=RULES[label], arrays=True)

    expected = {name: read(name) for name in RULES}
    # Use softmax to recover scores even for actions the greedy root rejects.
    soft = trees.targets(interior=RULES["both"], root={"temperature": 1.0}, arrays=True)
    np.testing.assert_array_equal(soft.policy[:, 3:], 0.0)
    p = soft.policy[:, :3]
    logs = np.log(p)
    scores = logs + (soft.value - (p * logs).sum(1, keepdims=True))
    worst = np.abs(scores - q).max()
    if not worst <= GAMMA * error + TOLERANCE:
        raise AssertionError(f"Q error {worst} exceeds the one-step bound")
    regrets = {}
    for name, result in expected.items():
        np.testing.assert_array_equal(result.policy[:, 3:], 0.0)
        np.testing.assert_allclose(result.policy.sum(1), 1.0, atol=TOLERANCE, rtol=0)
        loss = q.max(1) - (q * result.policy[:, :3]).sum(1)
        if name == "both" and not loss.max() <= 2 * GAMMA * error + TOLERANCE:
            raise AssertionError(f"regret {loss.max()} exceeds the greedy bound")
        regrets[name] = loss.mean()

    times = {name: [] for name in RULES}
    order = list(RULES)
    for _ in range(repeat):
        for label in order:
            elapsed, result = milliseconds(partial(read, label))
            times[label].append(elapsed)
            for before, after in zip(expected[label], result, strict=True):
                np.testing.assert_array_equal(before, after)
        order.append(order.pop(0))
    summary = ", ".join(
        f"{name} {statistics.median(t):.4f} ms loss {regrets[name]:.6f}"
        for name, t in times.items()
    )
    print(f"maximum Q error {worst:.3g}, {summary}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=int, default=1024)
    cli.add_argument("--budget", type=int, nargs="+", default=[6, 48])
    cli.add_argument("--repeat", type=int, default=12)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--jax", action="store_true")
    args = cli.parse_args()
    if min(args.rows, args.repeat, args.workers) < 1 or min(args.budget) < 3:
        cli.error("use positive counts and at least three visits to cover the moves")
    if args.jax:
        import jax

        jax.config.update("jax_enable_x64", True)
        print("JAX", jax.__version__, jax.devices()[0])
    workers = args.workers if args.cuda is None else 1
    roots = np.arange(args.rows, dtype=np.int32)
    for width in (4, 16):
        for error in (0.0, 0.25):
            data, q = task(args.rows, width, error)
            build, table = milliseconds(
                partial(Table.from_columns, **data, workers=workers, cuda=args.cuda)
            )
            for budget in args.budget:
                print(
                    f"width {width} error {error} visits {budget} rows {args.rows}",
                    flush=True,
                )
                options = {"budget": budget, "candidates": 3}
                trees = table.search(roots, retain_tree=True, **options)
                report = trees.result(arrays=True)
                if not (report.visits[:, :3] > 0).all():
                    raise AssertionError("missing root action")
                if args.jax:
                    baseline = original(data, roots, table, build, options, args.repeat)
                    check(baseline, report, atol=TOLERANCE)
                revalue(trees, q, error, args.repeat)
                check(report, trees.result(arrays=True), atol=0.0)


if __name__ == "__main__":
    main()
