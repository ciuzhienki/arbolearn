"""From root scores to recorded-action returns, comparing Rust and JAX with RLax."""

import argparse
import importlib
import statistics
from collections import defaultdict

import numpy as np
from _timing import Comparisons, milliseconds, p95
from _traces import oracle
from arbolearn_native import AdvantageBatch, RootBatch, TraceBatch

# Pair like-for-like inputs, including transfer when a path starts on the host.
PAIRS = (
    ("current_once", "jax_steps_host"),
    ("fixed_once", "jax_fixed_host"),
    ("fixed_recorded", "jax_fixed_ready_host"),
    # Also keep the stricter historical comparison against a resident
    # JAX result. Rust has already returned a host array here.
    ("fixed_recorded", "jax_fixed_ready"),
)


def measure(shape, method, args, ref, summary):
    device, repeat = args.cuda, args.repeat
    steps, lanes, roots, width = shape
    ordered = roots is None
    if ordered:
        roots = steps * lanes
    rng = np.random.default_rng(args.seed)
    q = rng.normal(size=(roots, width))
    mask = rng.random(q.shape) > 0.2
    mask[:, 0] = True
    r = rng.normal(size=(steps, lanes))
    d = (rng.random(size=r.shape) > 0.05).astype(np.float64)
    ids = (
        np.arange(roots, dtype=np.uint32).reshape(r.shape)
        if ordered
        else rng.integers(roots, size=r.shape, dtype=np.uint32)
    )
    indices = None if ordered else ids
    resident = RootBatch(q, eligible=mask, cuda=device)
    centered = method == "advantages"
    state = centered or method == "vtrace"
    fixed = {"gamma": 0.97} if centered else {}
    if state:
        a = rng.integers(width, size=r.shape, dtype=np.uint32)
        a[~mask[ids, a]] = 0
        b = rng.uniform(0.01, 1.0, size=r.shape)
        cuts = rng.random(size=r.shape) < 0.03
        cuts[-1] = True
        bootstrap = rng.normal(size=r.shape)
        source = (q, mask, r, d, indices, a, b, cuts, bootstrap)
    else:
        a = rng.integers(width, size=(steps - 1, lanes), dtype=np.int32)
        a[~mask[ids[:-1], a]] = 0
        a[rng.random(size=a.shape) < 0.03] = -1
        b = rng.uniform(0.01, 1.0, size=a.shape) if method == "retrace" else None
        source = (q, mask, r, d, indices, a, b)
    expected = oracle.roots(source, centered=centered)
    others = []
    if ref is not None:
        other, others = ref.roots(source, state=state, centered=centered)
        np.testing.assert_allclose(other, expected, atol=2e-12, rtol=0, equal_nan=False)
        expected = other
    workers = 1 if device is not None else args.workers

    rule = {"temperature": 0.25, "workers": workers}
    policy = resident.prepare(**rule)

    def direct(roots=resident, options=rule):
        if state:
            prepare = roots.advantages if centered else roots.vtrace
            return prepare(
                r,
                d,
                a,
                b,
                roots=indices,
                cuts=cuts,
                bootstrap=bootstrap,
                **options,
                **fixed,
            )
        return roots.traces(r, d, a, successors=indices, behavior=b, **options)

    def via_host():
        p, v = resident.targets(temperature=0.25, arrays=True, workers=workers)
        if state:
            values = v[ids]
            following = np.where(cuts, bootstrap, np.roll(values, -1, axis=0))
            prepare = AdvantageBatch if centered else TraceBatch.vtrace
            return prepare(
                r,
                d,
                values,
                following,
                target=p[ids, a],
                behavior=b,
                cuts=cuts,
                cuda=device,
                **fixed,
            )
        slot = np.maximum(a, 0)
        w = np.where(a >= 0, p[ids[:-1], slot], 0.0)
        return TraceBatch(r, d, v[ids], q[ids[:-1], slot], w, behavior=b, cuda=device)

    def run(batch):
        if centered:
            return batch.run(trace_decay=0.85, arrays=True)
        return batch.run(gamma=0.97, trace_decay=0.85, arrays=True)

    prepared = direct()
    calls = [
        ("direct", lambda: run(direct())),
        ("via_host", lambda: run(via_host())),
        ("fixed", lambda: run(direct(policy, {}))),
        ("prepare_and_run", lambda: run(direct(resident.prepare(**rule), {}))),
        ("scan_only", lambda: run(prepared)),
        *others,
    ]
    if state:
        inputs = {"roots": indices, "cuts": cuts, "bootstrap": bootstrap}
        settings = {
            "gamma": 0.97,
            "trace_decay": 0.85,
            "advantages": centered,
            "arrays": True,
        }
        data = (r, d, a, b)
        record = "record"
        returns = "returns"
    else:
        inputs = {"successors": indices, "behavior": b}
        settings = {"gamma": 0.97, "trace_decay": 0.85, "arrays": True}
        data = (r, d, a)
        record = "record_actions"
        returns = "action_returns"

    def add_lookups(prefix, source, frozen):
        recording = getattr(frozen, record)(*data, **inputs)
        current = getattr(source, returns)
        fixed_lookup = getattr(frozen, returns)
        calls.extend(
            [
                (
                    prefix + "current_once",
                    lambda: current(*data, **inputs, **settings, **rule),
                ),
                (
                    prefix + "fixed_once",
                    lambda: fixed_lookup(*data, **inputs, **settings),
                ),
                (
                    prefix + "fixed_recorded",
                    lambda: recording.returns(frozen, **settings),
                ),
            ]
        )

    add_lookups("", resident, policy)
    if args.previous_module:
        prior = importlib.import_module(args.previous_module)
        source = prior.RootBatch(q, eligible=mask, cuda=device)
        add_lookups("previous_", source, source.prepare(**rule))
    if args.fixed_only:
        calls = [(name, run) for name, run in calls if "fixed" in name]
    timing = {name: [] for name, _ in calls}
    check = oracle.Agreement(expected)
    # Shuffle independently of the generated problem. A fixed rotation always puts the same two implementations next to each other.
    order = np.random.default_rng(args.order_seed)
    after = defaultdict(list)
    previous = None
    # Warm once. Optional blocks isolate the steady-state cost of
    # consecutive identical requests while keeping equal sample counts.
    for start in range(-args.block_size, repeat, args.block_size):
        count = 1 if start < 0 else min(args.block_size, repeat - start)
        order.shuffle(calls)
        for name, launch in calls:
            for _ in range(count):
                time, value = milliseconds(launch)
                if start >= 0:
                    timing[name].append(time)
                    if args.by_previous:
                        after[previous, name].append(time)
                previous = name
                check(value)
                del value
    stats = {k: statistics.median(v) for k, v in timing.items()}
    result = " ".join(f"{k}={ms:.4f}" for k, ms in stats.items())
    print(
        f"time={steps} lanes={lanes} roots={roots} width={width} method={method} ordered={ordered} error={check.max_error:.3g} {result}",
        flush=True,
    )

    if args.spread:
        tails = {k: p95(v) for k, v in timing.items()}
        print("p95", *(f"{k}={ms:.4f}" for k, ms in tails.items()), flush=True)
        stats.update({f"p95_{k}": ms for k, ms in tails.items()})
    for (predecessor, name), samples in sorted(after.items()):
        print(
            f"previous={predecessor} call={name} trials={len(samples)}"
            f" median={statistics.median(samples):.4f} p95={p95(samples):.4f}"
        )
    for name, baseline in PAIRS:
        summary.record(stats, name, baseline)
    for name in dict.fromkeys(name for name, _ in PAIRS):
        summary.record(stats, name, "previous_" + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument(
        "--previous-module",
        help="also compare a second native package with the same recording methods",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=1,
        help="measure this many consecutive calls before switching (one warmup)",
    )
    parser.add_argument("--cuda", type=int)
    parser.add_argument("--seed", type=int, default=243009, help="input data seed")
    parser.add_argument("--order-seed", type=int, default=24, help="timing order seed")
    parser.add_argument("--workers", type=int, default=4, help="CPU worker limit")
    parser.add_argument("--spread", action="store_true", help="also report p95 times")
    parser.add_argument(
        "--by-previous",
        action="store_true",
        help="also group warm call latencies by the preceding benchmark call",
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=["vtrace", "advantages", "tree_backup", "retrace"],
        help="repeat to time specific recurrences",
    )
    parser.add_argument(
        "--fixed-only",
        action="store_true",
        help="time repeated lookups without interleaving full policy updates",
    )
    parser.add_argument(
        "--shape",
        type=int,
        action="append",
        nargs=4,
        metavar=("TIME", "LANES", "ROOTS", "WIDTH"),
        help="repeatable case, use ROOTS=0 for one root per step in order",
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="use an independent NumPy recurrence without JAX or RLax",
    )
    parser.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require median and p95 no slower than JAX for every selected case",
    )
    args = parser.parse_args()
    if args.require_no_slower:
        if args.native_only:
            parser.error("a paired check needs JAX, incompatible with --native-only")
        args.spread = True
    if min(args.repeat, args.workers, args.block_size) < 1:
        parser.error("expected positive repeat count, block size and CPU worker limit")
    for steps, lanes, roots, width in args.shape or []:
        if min(steps, lanes, width) < 1 or roots < 0:
            parser.error("expected positive dimensions and a nonnegative root count")
    if min(args.seed, args.order_seed) < 0:
        parser.error("expected nonnegative seeds")
    with oracle.reference(args.native_only, cuda=args.cuda) as ref:
        run(args, parser, ref)


def run(args, parser, ref):
    summary = Comparisons()
    shapes = args.shape or [
        (32, 8, 32, 8),
        (128, 64, 512, 24),
        (64, 64, 4096, 64),
        (128, 32, 1024, 512),
        (256, 128, 8192, 64),
        (256, 128, None, 64),
    ]
    methods = args.method or ("tree_backup", "retrace", "vtrace", "advantages")
    for steps, lanes, roots, width in shapes:
        for method in methods:
            measure(
                (steps, lanes, roots or None, width),
                method,
                args,
                ref,
                summary,
            )
    summary.report()
    if args.require_no_slower:
        pairs = PAIRS[1:] if args.fixed_only else PAIRS
        expected = dict.fromkeys(pairs, len(shapes) * len(methods))
        if issues := summary.regressions(expected):
            parser.error("\n".join(issues))


if __name__ == "__main__":
    main()
