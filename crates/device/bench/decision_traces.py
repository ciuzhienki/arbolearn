"""Compare multi-player V-trace and advantages from fixed search labels with JAX."""

import argparse
import importlib
import statistics

import numpy as np
from _timing import Comparisons, milliseconds, p95
from _traces import oracle
from _traces.oracle import DECAY, GAMMA
from arbolearn_native import Table
from joint import TEMPERATURE, problem


def pairs(args):
    # A one-shot call includes reading the trajectory from the host.
    # Rust-host additionally builds reusable edges on every invocation.
    scopes = [("once", "host")]
    if not args.vary_cuts:
        scopes.extend([("recorded", "device"), ("ready", "ready")])
    for backend in ("JAX", "prefix") if args.parallel else ("JAX",):
        for left, right in scopes:
            yield f"Rust-{left}", f"{backend}-{right}"


def sample(rows, lanes, policy, legal):
    # Choose both visited and legal zero-mass moves. A live final step has its own bootstrap.
    rng = np.random.default_rng(9742)
    shape = (rows, lanes)
    count, width = policy.shape
    roots = rng.integers(count, size=shape, dtype=np.uint32)
    best = policy.argmax(axis=1).astype(np.uint32)[roots]
    actions = rng.integers(width, size=shape, dtype=np.uint32)
    actions = np.where(legal[roots, actions] & (rng.random(shape) < 0.5), actions, best)
    cuts = rng.random(shape) < 0.03
    cuts[-1] = True
    return (
        rng.normal(size=(*shape, 2)),
        (rng.random(shape) >= 0.05).astype(np.float64),
        actions,
        rng.uniform(0.01, 0.5, size=shape),
        roots,
        cuts,
        rng.normal(size=(*shape, 2)),
    )


def measure(args, summary, batch, labels, trajectory, ref, *, centered, previous):
    r, d, a, mu, ids, cuts, end = trajectory
    method = batch.advantages if centered else batch.vtrace
    gamma = {"gamma": GAMMA}

    def prepare(fn=method):
        return fn(
            r,
            d,
            a,
            mu,
            roots=ids,
            cuts=cuts,
            bootstrap=end,
            **(gamma if centered else {}),
        )

    def run(edges, *, compensated=False):
        return edges.run(
            trace_decay=DECAY,
            arrays=True,
            compensated=compensated,
            **({} if centered else gamma),
        )

    expected = oracle.decisions(*labels, trajectory, centered=centered)
    others = []
    if ref is not None:
        other, others = ref.decisions(
            labels, trajectory, centered=centered, parallel=args.parallel
        )
        np.testing.assert_allclose(other, expected, atol=2e-12, rtol=0, equal_nan=False)
        expected = other
    recording = batch.record(r, d, a, mu, roots=ids, cuts=cuts, bootstrap=end)
    if args.spread and not args.vary_cuts and not centered and args.cuda is not None:
        print(
            f"trajectory_bytes={sum(x.nbytes for x in trajectory)} "
            f"recording_bytes={recording.device_bytes}",
            flush=True,
        )
    frozen = prepare()

    check = oracle.Agreement(expected)
    check(run(frozen, compensated=True))

    def once(source):
        return source.returns(
            r,
            d,
            a,
            mu,
            roots=ids,
            cuts=cuts,
            bootstrap=end,
            gamma=GAMMA,
            trace_decay=DECAY,
            advantages=centered,
            arrays=True,
        )

    def replay(tape, source):
        return tape.returns(
            source, gamma=GAMMA, trace_decay=DECAY, advantages=centered, arrays=True
        )

    readers = [
        ("Rust-host", lambda: run(prepare())),
        ("Rust-once", lambda: once(batch)),
        ("Rust-recorded", lambda: replay(recording, batch)),
        ("Rust-ready", lambda: run(frozen)),
    ]
    if others:
        # Interleave ordinary readers as in the original paired benchmark.
        readers = [
            others[0],
            *readers[:2],
            others[1],
            readers[2],
            others[2],
            readers[3],
            *others[3:],
        ]
    if previous is not None:
        old = previous.advantages if centered else previous.vtrace
        readers.extend(
            [
                ("previous-host", lambda: run(prepare(old))),
                ("previous-once", lambda: once(previous)),
            ]
        )
        if not args.vary_cuts:
            old_tape = previous.record(r, d, a, mu, roots=ids, cuts=cuts, bootstrap=end)
            old_ready = prepare(old)
            readers.extend(
                [
                    ("previous-recorded", lambda: replay(old_tape, previous)),
                    ("previous-ready", lambda: run(old_ready)),
                ]
            )
    if args.vary_cuts:
        # Resident traces describe the old boundaries. The host readers see
        # the same updated mask, including the two JAX implementations.
        readers = [(n, f) for n, f in readers if n.endswith(("-host", "-once"))]
        rng = np.random.default_rng(7903)
    times = {name: [] for name, _ in readers}
    for turn in range(args.repeat + 2):
        if args.vary_cuts:
            cuts[:] = rng.random(cuts.shape) < 0.03
            cuts[-1] = True
            check.expected = oracle.decisions(*labels, trajectory, centered=centered)
        for name, reader in readers:
            elapsed, actual = milliseconds(reader)
            check(actual)
            del actual
            if turn >= 2:
                times[name].append(elapsed)
        readers.append(readers.pop(0))
    stats = {k: statistics.median(v) for k, v in times.items()}
    costs = ", ".join(f"{name}={value:.4f}" for name, value in stats.items())
    print(
        f"{method.__name__} {d.shape[0]}x{d.shape[1]} roots={batch.shape[0]} {costs}",
        flush=True,
    )
    if args.spread:
        tails = {k: p95(v) for k, v in times.items()}
        stats.update(("p95_" + k, v) for k, v in tails.items())
        print(
            f"max_error={check.max_error:.2e} p95",
            *(f"{k}={v:.4f}" for k, v in tails.items()),
            flush=True,
        )

    for left, right in pairs(args):
        summary.record(stats, left, right)
    for kind in ("once", "host", "recorded", "ready"):
        summary.record(stats, f"Rust-{kind}", f"previous-{kind}")


def compare(args, ref, summary, steps, lanes, count):
    data = problem(16, count)

    def snapshot(cls):
        table = cls.from_columns(
            **data, cuda=args.cuda, workers=args.workers if args.cuda is None else 1
        )
        trees = table.search(
            list(range(count)), budget=8, candidates=8, max_depth=1, retain_tree=True
        )
        return trees.decisions(root={"temperature": TEMPERATURE})

    batch = snapshot(Table)
    previous = snapshot(args.previous.Table) if args.previous is not None else None
    policy, values = batch.targets(arrays=True)
    labels = policy, values
    if previous is not None:
        for a, b in zip(labels, previous.targets(arrays=True), strict=True):
            np.testing.assert_array_equal(a, b)
    trajectory = sample(steps, lanes, policy, data["legal"])
    for centered in (False, True):
        measure(
            args,
            summary,
            batch,
            labels,
            trajectory,
            ref,
            centered=centered,
            previous=previous,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--shape",
        nargs=3,
        action="append",
        metavar=("STEPS", "LANES", "ROOTS"),
        type=int,
    )
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--repeat", type=int, default=15)
    cli.add_argument(
        "--spread",
        action="store_true",
        help="also report maximum absolute error and nearest-rank p95 latency in ms",
    )
    cli.add_argument(
        "--vary-cuts",
        action="store_true",
        help="resample episode boundaries every round and compare fresh inputs only",
    )
    cli.add_argument(
        "--parallel",
        action="store_true",
        help="also compare a compiled JAX associative scan of the same affine backups",
    )
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="use an independent NumPy recurrence without JAX or RLax",
    )
    cli.add_argument(
        "--previous-module",
        help="interleave another native wheel under a second module name",
    )
    cli.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require median and p95 no slower than each JAX implementation at the same input residency",
    )
    args = cli.parse_args()
    if args.require_no_slower:
        if args.native_only:
            cli.error("a paired check needs JAX, incompatible with --native-only")
        args.spread = True
    args.previous = (
        importlib.import_module(args.previous_module) if args.previous_module else None
    )
    if args.native_only and args.parallel:
        cli.error("--parallel benchmarks JAX and requires the default comparison")
    with oracle.reference(args.native_only, rlax=False, cuda=args.cuda) as ref:
        run(args, cli, ref)


def run(args, cli, ref):
    summary = Comparisons()
    shapes = args.shape or [
        (8, 1, 64),
        (128, 64, 4096),
        (256, 128, 4096),
        (2048, 8, 64),
    ]
    for shape in shapes:
        if min(args.workers, args.repeat, *shape) < 1:
            cli.error("use positive counts")
        compare(args, ref, summary, *shape)
    summary.report()
    if args.require_no_slower:
        expected = dict.fromkeys(pairs(args), 2 * len(shapes))
        if issues := summary.regressions(expected):
            cli.error("\n".join(issues))


if __name__ == "__main__":
    main()
