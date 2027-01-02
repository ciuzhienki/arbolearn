"""Compare state targets from the native tree path scan with RLax V-trace."""

import argparse
import statistics

import numpy as np
from _timing import Comparisons, balanced, milliseconds, p95
from _traces import oracle
from arbolearn_native import AdvantageBatch, TraceBatch, gae, vtrace


def _stats(times, spread):
    for name, samples in times.items():
        yield f"{name}={statistics.median(samples):.4f}"
    if spread:
        for name, samples in times.items():
            yield f"p95_{name}={p95(samples):.4f}"


def compare(
    steps,
    lanes,
    cuda,
    repeat,
    ref,
    *,
    on_policy,
    continuous,
    advantages,
    spread=False,
    workers=1,
    summary=None,
):
    shape = steps, lanes
    inputs = oracle.state_inputs(steps, lanes, continuous)
    *data, target, behavior, cuts = inputs
    rewards, discounts, values, following = data
    options = {} if on_policy else {"target": target, "behavior": behavior}
    expected = oracle.state_returns(
        *data, behavior if on_policy else target, behavior, cuts, centered=advantages
    )
    extra = []
    first = ""
    if summary is not None:
        extra = ref.state_scans(
            inputs, on_policy=on_policy, advantages=advantages, continuous=continuous
        )
    elif ref is not None:
        startup, other, extra = ref.states(
            inputs,
            on_policy=on_policy,
            advantages=advantages,
            continuous=continuous,
        )
        np.testing.assert_allclose(other, expected, atol=2e-12, rtol=0, equal_nan=False)
        expected = other
        first = f" first_jax={startup:.3f}"

    def prepare():
        if advantages:
            return AdvantageBatch(*data, gamma=0.97, cuts=cuts, cuda=cuda, **options)
        return TraceBatch.vtrace(*data, cuts=cuts, cuda=cuda, **options)

    def run(frozen):
        if advantages:
            return frozen.run(trace_decay=0.85, arrays=True)
        return frozen.run(gamma=0.97, trace_decay=0.85, arrays=True)

    frozen = prepare()
    cases = [
        (
            "native_host",
            lambda: vtrace(
                *data,
                cuts=cuts,
                cuda=cuda,
                **options,
                advantages=advantages,
                workers=workers,
                gamma=0.97,
                trace_decay=0.85,
                arrays=True,
            ),
        ),
        ("native_pack", lambda: run(prepare())),
        ("native_ready", lambda: run(frozen)),
    ]
    if extra:
        cases.insert(2, extra[0])
        cases.extend(extra[1:])
    if continuous:
        path = np.concatenate((values, following[-1:]))
        cases.append(
            (
                "native_path",
                lambda: vtrace(
                    rewards,
                    discounts,
                    path,
                    cuda=cuda,
                    workers=workers,
                    **options,
                    advantages=advantages,
                    gamma=0.97,
                    trace_decay=0.85,
                    arrays=True,
                ),
            )
        )
        if ref is not None and summary is None:
            cases.append(
                ref.state_path(
                    rewards,
                    discounts,
                    path,
                    target,
                    behavior,
                    on_policy=on_policy,
                    advantages=advantages,
                )
            )
    times = {name: [] for name, _ in cases}
    scratch = np.empty_like(expected)
    error = 0.0
    for iteration in range(repeat + 1):
        for name, call in balanced(cases, iteration):
            ms, result = milliseconds(call)
            if iteration:
                times[name].append(ms)
            if result.shape != shape:
                raise AssertionError(result.shape)
            np.subtract(np.asarray(result), expected, out=scratch)
            np.abs(scratch, out=scratch)
            diff = scratch.max()
            if not diff <= 2e-12:
                raise AssertionError((name, iteration, diff))
            error = max(error, diff)
            del result
    if summary is not None:
        estimates = {k: statistics.median(v) for k, v in times.items()}
        estimates.update({"p95_" + k: p95(v) for k, v in times.items()})
        for left, right in oracle.state_pairs(1, continuous=continuous):
            summary.record(estimates, left, right)
    kind = "on" if on_policy else "off"
    method = "advantages" if advantages else "vtrace"
    print(
        f"{method} {steps}x{lanes} {kind} continuous={continuous} max={error:.2e}{first}",
        *_stats(times, spread),
        flush=True,
    )


def compare_edges(steps, lanes, cuda, repeat, continuous, *, spread=False):
    # At this fixed decay both V - decay * Q and the last bootstrap vanish in every layout.
    rng = np.random.default_rng(21423)
    shape = (steps, lanes)
    r = rng.normal(size=shape)
    d = np.ones(shape)
    if not continuous:
        d[rng.random(shape) < 0.05] = 0.0
    zeros = np.zeros(shape)
    ones = np.ones_like(zeros[:-1])
    decay = 0.85
    independent = zeros.copy()
    independent[:-1] = decay
    full = TraceBatch(r, d, independent, ones, ones, cuda=cuda)
    shared = TraceBatch(r, d, zeros, zeros[:-1], ones, cuda=cuda)
    edges = TraceBatch.from_edges(r, d, cuda=cuda)
    layouts = {"full": full, "shared": shared, "edges": edges}
    for batch, count in zip(layouts.values(), (5, 4, 2), strict=True):
        if batch.input_bytes != count * r.nbytes:
            raise AssertionError((count, r.nbytes, batch.input_bytes))

    def run(batch, precise):
        return batch.run(
            gamma=0.97, trace_decay=decay, arrays=True, compensated=precise
        )

    cases = [
        (name + ("_compensated" if precise else ""), batch, precise)
        for precise in (False, True)
        for name, batch in layouts.items()
    ]
    times = {k: [] for k, _, _ in cases}
    reference = run(full, False)
    delta = np.empty_like(reference)
    for i in range(1 + repeat):
        for name, batch, precise in balanced(cases, i):
            ms, actual = milliseconds(
                lambda batch=batch, precise=precise: run(batch, precise)
            )
            if i:
                times[name].append(ms)
            np.subtract(actual, reference, out=delta)
            np.abs(delta, out=delta)
            if not delta.max() <= 2e-12:
                raise AssertionError((name, i, delta.max()))
            del actual
    print(
        f"edges {steps}x{lanes} {continuous=}",
        *(f"{name}_bytes={batch.input_bytes}" for name, batch in layouts.items()),
        *_stats(times, spread),
        flush=True,
    )


def check_precision(cuda, ref):
    # A correction of order 1e16 can lose the unit reward before it is added back to the baseline. Use the analytic result, independently of the implementation being compared.
    almost = float(np.nextafter(1.0, 0.0))
    for reward, ratio, decay in [
        (1.0, 1.0, 1.0),
        (-1.0, almost, 1.0),
        (-1.0, 1.0, almost),
    ]:
        r = np.array([[0.0], [reward]])
        d = np.array([[1.0], [0.0]])
        v = np.array([[0.0], [1e16]])
        following = np.array([[1e16], [0.0]])
        p = np.array([[1.0], [ratio]])
        last = (1.0 - ratio) * 1e16 + ratio * reward
        expected = np.array([0.5 * ((1.0 - decay) * 1e16 + decay * last), last])
        native = vtrace(
            r,
            d,
            v,
            following,
            target=p,
            behavior=np.ones_like(p),
            gamma=0.5,
            trace_decay=decay,
            arrays=True,
            cuda=cuda,
        )[:, 0]
        np.testing.assert_allclose(native, expected, atol=4e-16, rtol=0)
        extra = ""
        if ref is not None:
            result = ref.boundary(v, following, r, d, p, decay)
            extra = f" rlax={result.tolist()}"
        print(
            f"boundary {ratio=} {decay=} expected={expected.tolist()} native={native.tolist()}{extra}",
            flush=True,
        )


def check_advantages(cuda, ref):
    m = 2.0**54
    rewards = np.array([[-m], [m], [1.0]])
    discounts = np.array([[1.0], [1.0], [0.0]])
    zeros = np.zeros_like(rewards)
    batch = AdvantageBatch(rewards, discounts, zeros, zeros, cuda=cuda)
    saved = batch.run(compensated=True, arrays=True)
    np.testing.assert_array_equal(saved[:, 0], [1.0, m, 1.0])
    ordinary = batch.run()[0][0]
    extra = ""
    if ref is not None:
        other = ref.gae(rewards, discounts, 1.0, np.zeros(4))
        extra = f" rlax={float(other[0])}"
    print(
        f"cancellation expected=1 ordinary={ordinary} compensated={saved[0, 0]}{extra}",
        flush=True,
    )

    values = np.full((4, 1), 1e16)
    r = np.ones((3, 1))
    d = np.ones_like(r)
    expected = np.array([1.75, 1.5, 1.0])
    native = gae(
        r, d, values[:-1], values[1:], trace_decay=0.5, arrays=True, cuda=cuda
    )[:, 0]
    np.testing.assert_array_equal(native, expected)
    extra = ""
    if ref is not None:
        other = ref.gae(r, d, 0.5, values[:, 0])
        extra = f" rlax={other.tolist()}"
    print(
        f"gae expected={expected.tolist()} native={native.tolist()}{extra}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--cuda", type=int)
    parser.add_argument(
        "--spread", action="store_true", help="also report nearest-rank p95"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="CPU workers for the direct host scan"
    )
    parser.add_argument(
        "--shape", nargs=2, action="append", type=int, metavar=("STEPS", "LANES")
    )
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--advantages", action="store_true")
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="use an independent NumPy recurrence without JAX or RLax",
    )
    parser.add_argument(
        "--paired-scan",
        action="store_true",
        help="compare serial and parallel JAX scans with the same host outputs, without RLax",
    )
    parser.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require both median and p95 for each --paired-scan case",
    )
    args = parser.parse_args()
    if args.require_no_slower:
        args.paired_scan = True
    if args.paired_scan:
        if args.native_only:
            parser.error("a paired scan needs JAX, incompatible with --native-only")
        args.spread = True
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if args.workers < 1 or (args.cuda is not None and args.workers != 1):
        parser.error("workers must be positive and equal to one on CUDA")
    if args.shape and any(min(shape) < 1 for shape in args.shape):
        parser.error("each shape needs positive steps and lanes")
    if args.workers != 1:
        print(f"native_host uses {args.workers} CPU workers", flush=True)
    with oracle.reference(
        args.native_only, rlax=not args.paired_scan, cuda=args.cuda
    ) as ref:
        run(args, parser, ref)


def run(args, parser, ref):
    summary = Comparisons() if args.paired_scan else None
    rlax = None if args.paired_scan else ref
    if args.advantages:
        check_advantages(args.cuda, rlax)
    else:
        check_precision(args.cuda, rlax)
    shapes = args.shape or [
        (32, 8),
        (128, 64),
        (256, 128),
        (2048, 128),
        (8192, 8),
    ]
    for steps, lanes in shapes:
        if args.advantages:
            compare_edges(
                steps,
                lanes,
                args.cuda,
                args.repeat,
                args.continuous,
                spread=args.spread,
            )
        for on_policy in (False, True):
            compare(
                steps,
                lanes,
                args.cuda,
                args.repeat,
                ref,
                on_policy=on_policy,
                continuous=args.continuous,
                advantages=args.advantages,
                workers=args.workers,
                spread=args.spread,
                summary=summary,
            )
    if summary is not None:
        summary.report()
        pairs = oracle.state_pairs(len(shapes), continuous=args.continuous)
        if args.require_no_slower and (issues := summary.regressions(pairs)):
            parser.error("\n".join(issues))


if __name__ == "__main__":
    main()
