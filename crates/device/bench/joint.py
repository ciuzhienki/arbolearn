"""Compare mixed-actor training targets at depth one against a compiled JAX search.

Use --native-only to check mixed-actor targets against NumPy without loading JAX.
"""

import argparse
import statistics

import numpy as np
from _timing import check, milliseconds, planning_reference
from arbolearn_native import Table

TEMPERATURE = 0.75


def problem(width, states):
    # Each row has two fixed payoff coordinates. The acting player alternates. Unique priors prevent a near tie from changing which moves reach the budget.
    rows = np.arange(states, dtype=np.int32)
    i = rows[:, None]
    a = np.arange(width, dtype=np.int32)
    return {
        "player": rows % 2,
        "value": np.column_stack(((rows % 11 - 5) / 16, (rows % 9 - 4) / 8)),
        "legal": (i + a) % 7 != 0,
        "priors": ((a + 3 * i) % width + 1).astype(np.float64),
        "child": (i + 5 * a + 1) % len(rows),
        "reward": np.stack(((a + 2 * i) % 13 - 6, (i - 3 * a) % 17 - 8), axis=-1) / 4,
        "discount": np.full((len(rows), width), 0.5),
    }


def numpy_targets(actor, visits, q):
    visited = visits > 0
    x = np.take_along_axis(q, actor[:, None, None], axis=2)[:, :, 0]
    masked = np.where(visited, x, -np.inf)
    best = masked.max(axis=1, keepdims=True)
    weights = np.exp((masked - best) / TEMPERATURE)
    pi = weights / weights.sum(axis=1, keepdims=True)
    return pi, np.einsum("ba,bap->bp", pi, np.where(visited[:, :, None], q, 0.0))


def native_reference(data, slots, budget, baseline):
    slot_ids = np.asarray(slots, dtype=np.int32)
    visited = baseline.visits > 0
    legal = data["legal"][slot_ids]
    np.testing.assert_array_equal(visited & legal, visited)
    np.testing.assert_array_equal(
        baseline.visits.sum(axis=1, dtype=np.int64),
        np.where(legal.sum(axis=1) > 1, budget, 0),
    )
    rows, actions = np.nonzero(visited)
    source = slot_ids[rows]
    visited_q = np.zeros_like(baseline.qvalues)
    visited_q[rows, actions] = (
        data["reward"][source, actions]
        + data["discount"][source, actions][:, None]
        * data["value"][data["child"][source, actions]]
    )
    np.testing.assert_allclose(
        baseline.qvalues[rows, actions],
        visited_q[rows, actions],
        atol=1e-12,
        rtol=0,
        equal_nan=False,
    )
    actors = data["player"][slot_ids]

    def ready():
        return numpy_targets(actors, baseline.visits, visited_q)

    return ready


def jax_calls(data, slots, options):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search
    from device_oracle import predict, recurrent

    @jax.jit
    def targets(actor, visits, q):
        x = jnp.take_along_axis(q, actor[:, None, None], axis=2)[:, :, 0]
        pi = jax.nn.softmax(jnp.where(visits > 0, x / TEMPERATURE, -jnp.inf), axis=1)
        return pi, jnp.einsum("ba,bap->bp", pi, q)

    @jax.jit
    def train(root, params, key):
        out = search(root, params, key, recurrent, **options)
        return targets(root.player, out.visits, out.qvalues)

    params = jax.tree.map(jnp.asarray, data)
    root = predict(params, jnp.asarray(slots, dtype=jnp.int32))
    key = jax.random.key(0)
    report = search(root, params, key, recurrent, **options)

    def compiled():
        return jax.device_get(train(root, params, key))

    def ready():
        return jax.device_get(targets(root.player, report.visits, report.qvalues))

    return jax.device_get(report), compiled, ready


def compare(batch, width, budget, states, args):
    data = problem(width, states)
    slots = [i % len(data["player"]) for i in range(batch)]
    options = {"budget": budget, "candidates": budget, "max_depth": 1}
    table = Table.from_columns(
        **data, cuda=args.cuda, workers=args.workers if args.cuda is None else 1
    )
    rule = {"temperature": TEMPERATURE}

    def build():
        return table.search(slots, **options, retain_tree=True)

    def rust(trees):
        return trees.targets(root=rule, arrays=True)

    trees = build()
    if getattr(args, "native_only", False):
        baseline = table.search(slots, **options, arrays=True)
        ready = native_reference(data, slots, budget, baseline)
        compiled = None
        ready_name = "NumPy-ready"
    else:
        baseline, compiled, ready = jax_calls(data, slots, options)
        ready_name = "JAX-ready"

    check(baseline, trees.result(arrays=True), atol=1e-12)
    # Also check deterministic ties on both coordinates using the actor's first maximum.
    q = np.asarray(baseline.qvalues)
    actor = data["player"][slots]
    scores = np.take_along_axis(q, actor[:, None, None], axis=2)[:, :, 0]
    best = np.argmax(np.where(baseline.visits > 0, scores, -np.inf), axis=1)
    policy, payoff = trees.targets(root={"argmax": True}, arrays=True)
    np.testing.assert_array_equal(policy, np.arange(width) == best[:, None])
    np.testing.assert_allclose(
        payoff, q[np.arange(batch), best], atol=1e-12, rtol=0, equal_nan=False
    )
    expected = ready()
    calls = [
        ("Rust-search", lambda: rust(build())),
        (ready_name, ready),
        ("Rust-ready", lambda: rust(trees)),
    ]
    if compiled is not None:
        calls.insert(0, ("JAX-search", compiled))

    def measure(run):
        elapsed, actual = milliseconds(run)
        for old, new in zip(expected, actual, strict=True):
            np.testing.assert_allclose(old, new, atol=1e-12, rtol=0, equal_nan=False)
        return elapsed

    def summary(kind, times):
        costs = ", ".join(
            f"{name}={statistics.median(sample):.4f}" for name, sample in times.items()
        )
        print(
            f"{kind} {batch}x{width} states={states} visits={budget}"
            f" tree_bytes={trees.tree_bytes} {costs}",
            flush=True,
        )

    times = {name: [] for name, _ in calls}
    for turn in range(args.repeat + 2):
        for name, run in calls:
            elapsed = measure(run)
            if turn >= 2:
                times[name].append(elapsed)
        calls.append(calls.pop(0))
    summary("joint", times)

    if args.grouped:
        # Keep running just one reader at a time. This exposes how much the other readers and full searches disturb a small working set.
        grouped = {}
        for name, run in [(ready_name, ready), ("Rust-ready", lambda: rust(trees))]:
            grouped[name] = [measure(run) for _ in range(args.repeat + 2)][2:]
        report_times = []
        for _ in range(args.repeat + 2):
            elapsed, actual = milliseconds(lambda: trees.result(arrays=True))
            check(baseline, actual, atol=1e-12)
            report_times.append(elapsed)
        grouped["Rust-report"] = report_times[2:]
        summary("grouped", grouped)

    # Repeated labels must leave all six public fields intact.
    check(baseline, trees.result(arrays=True), atol=1e-12)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--shape",
        nargs=3,
        action="append",
        metavar=("ROOTS", "ACTIONS", "VISITS"),
        type=int,
    )
    cli.add_argument(
        "--states", type=int, help="size of the model, cycling root IDs as needed"
    )
    cli.add_argument("--repeat", type=int, default=21)
    cli.add_argument(
        "--grouped",
        action="store_true",
        help="also time consecutive label reads and repeated reads of all six Rust fields",
    )
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="check Rust targets against NumPy without loading JAX",
    )
    args = cli.parse_args()
    if min(args.workers, args.repeat) < 1 or (
        args.states is not None and args.states < 1
    ):
        cli.error("use positive counts")
    if args.native_only:
        print(
            "Mixed actors, f64, median ms, Rust only, reference from NumPy",
            flush=True,
        )
    with planning_reference(args):
        for batch, width, budget in args.shape or [
            (1, 16, 8),
            (256, 16, 8),
            (4096, 16, 8),
            (4096, 64, 16),
        ]:
            if batch < 1 or width < 3 or not 1 <= budget <= width - (width + 6) // 7:
                cli.error(
                    "use at least three actions and at most one visit per legal slot"
                )
            compare(batch, width, budget, args.states or 64, args)
        if args.shape is None and args.states is None:
            compare(4096, 64, 16, 4096, args)


if __name__ == "__main__":
    main()
