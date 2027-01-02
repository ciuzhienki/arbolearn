"""Host timing and full per-field checks shared by the planning benchmarks."""

import json
import math
import statistics
import time
from collections import Counter
from contextlib import contextmanager, nullcontext


def jax_device(jax, cuda):
    """Reject a silent platform fallback or a different device ordinal."""
    platform = "cpu" if cuda is None else "gpu"
    index = 0 if cuda is None else cuda
    devices = jax.devices(platform)
    if not 0 <= index < len(devices) or devices[index].platform != platform:
        raise ValueError(f"JAX cannot run on {platform} device {index}")
    return devices[index]


def planning_reference(args):
    """Keep every JAX input, compiled call and result on the requested device."""
    if args.cuda is not None and args.cuda < 0:
        raise ValueError("expected a nonnegative CUDA index")
    if args.native_only:
        return nullcontext()
    import jax

    device = jax_device(jax, args.cuda)
    jax.config.update("jax_enable_x64", True)
    print(f"JAX {jax.__version__} on {device} ({device.device_kind})", flush=True)
    return jax.default_device(device)


def balanced(cases, iteration):
    """Keep warmup in input order, then balance position and predecessor.

    Each row of a Williams design adds the same offset to every entry
    of [0, 1, -1, 2, -2, ...] modulo the number of cases. For odd counts,
    also use the reverse rows so both directions occur equally often.
    No copying or scheduling takes place inside a timed call.
    """
    n = len(cases)
    if not iteration or n < 2:
        return cases
    block, offset = divmod(iteration - 1, n)
    row = [cases[offset]]
    for i in range(1, n):
        step = (i + 1) // 2 if i % 2 else -(i // 2)
        row.append(cases[(offset + step) % n])
    if n % 2 and block % 2:
        row.reverse()
    return row


def milliseconds(run):
    start = time.perf_counter()
    result = run()
    return (time.perf_counter() - start) * 1000, result


def check(left, right, *, atol=2e-6):
    import numpy as np

    for field in left._fields:
        a = getattr(left, field)
        b = getattr(right, field)
        if field in {"action", "visits"}:
            np.testing.assert_array_equal(a, b, err_msg=field)
        else:
            np.testing.assert_allclose(
                a, b, atol=atol, rtol=0, equal_nan=False, err_msg=field
            )


def rust_call(table, roots, options, *, lists=False):
    import numpy as np

    def run():
        if not lists:
            return table.search(roots, arrays=True, **options)
        result = table.search(roots, **options)
        return type(result)(*map(np.asarray, result))

    return run


def p95(samples):
    """Nearest rank, including the slowest observation for fewer than 20 runs."""
    return sorted(samples)[(95 * len(samples) - 1) // 100]


def binary_times(lines, batch, budget, repeat, workers, cuda, *, required):
    """Parse Rust warm samples in nanoseconds and verify the actual workload."""
    device = "cpu" if cuda is None else f"cuda:{cuda}"
    expected = f"backend={device} workers={workers}"
    headers = []
    times = {}
    for line in lines:
        if line.startswith("backend="):
            headers.append(line)
        if not line.startswith("timing="):
            continue
        row = json.loads(line.removeprefix("timing="))
        if not isinstance(row, dict) or any(
            type(row.get(k)) is not int or row[k] != v
            for k, v in (("batch", batch), ("budget", budget))
        ):
            raise ValueError("missing or different Rust batch or budget")
        name = row.get("name")
        ns = row.get("times_ns")
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in times
            or name.startswith("p95_")
            or not isinstance(ns, list)
            or not ns
            or len(ns) != repeat
            or not all(type(t) is int and t > 0 for t in ns)
        ):
            raise ValueError("invalid or duplicate Rust timings")
        times[name] = statistics.median(ns) * 1e-9
        times[f"p95_{name}"] = p95(ns) * 1e-9
    if headers != [expected]:
        raise ValueError(f"expected Rust {expected}, check the binary and --cuda")
    if missing := set(required).difference(times):
        raise ValueError(f"missing Rust timings for {sorted(missing)}")
    return times


def single_tree(root, predict):
    """JAX takes its tree dtype from value and normalizes priors before casting.

    Preserve the model state and operations in their original precision, as for
    a native f32 tree. Reward and discount are cast by the search adapter.
    """

    import numpy as np

    def narrow(node):
        return node._replace(value=node.value.astype(np.float32))

    def step(*args):
        edge = predict(*args)
        return edge._replace(child=narrow(edge.child))

    return narrow(root), step


def drift(reference, measured):
    """Report consequences of casting, including changes to the search path."""
    import numpy as np

    if reference._fields != measured._fields:
        raise ValueError("incompatible result fields")
    for a, b in zip(reference, measured, strict=True):
        if a.shape != b.shape or not np.isfinite(b).all():
            raise ValueError("incompatible or nonfinite search output")
    np.testing.assert_array_equal(reference.visits.sum(1), measured.visits.sum(1))
    changes = np.count_nonzero(reference.action != measured.action)
    paths = np.count_nonzero((reference.visits != measured.visits).any(axis=1))
    maxima = " ".join(
        f"max_{field}={np.max(np.abs(getattr(reference, field) - getattr(measured, field))):.4g}"
        for field in ("qvalues", "improved", "value", "policy_value")
    )
    return f"actions_changed={changes} visits_changed={paths} {maxima}"


def _names(names):
    keys = (names,) if isinstance(names, str) else tuple(names)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("expected a nonempty group of distinct engine names")
    return keys


def _pairs(comparison, candidates):
    _, left, right = comparison
    engines, references = _names(left), _names(right)
    if not set(engines).isdisjoint(references):
        raise ValueError("cannot compare an engine with itself")
    available = set(candidates)
    if not available.issuperset((*engines, *references)):
        raise ValueError(
            f"a timing comparison requires matching search semantics, "
            f"available engines are {sorted(available)}"
        )
    return [(a, b) for a in engines for b in references]


def search_gate(parser, examples):
    parser.add_argument(
        "--require-no-slower",
        nargs="+",
        metavar="ENGINE",
        help=(
            "time the named engines against every JAX reference and require both "
            f"warm median and p95 per case, e.g. {examples}"
        ),
    )


@contextmanager
def search_matrix(parser, args, references=("JAX",)):
    engines = args.require_no_slower
    if engines is None:
        yield None
        return
    if args.native_only:
        parser.error("--require-no-slower needs the JAX reference")
    summary = Comparisons()
    comparison = summary, engines, references
    try:
        pairs = _pairs(comparison, [*engines, *references])
    except ValueError as exc:
        parser.error(str(exc))
    yield comparison
    summary.report()
    count = len(args.batch) * len(args.budget)
    failures = summary.regressions(dict.fromkeys(pairs, count))
    if failures:
        raise SystemExit("\n".join(failures))


def selected_calls(calls, comparison):
    """Retain every named pair and reject unknown schedules before warmup."""
    if comparison is None:
        return calls
    calls = list(calls)
    pairs = _pairs(comparison, (k for k, _ in calls))
    wanted = {k for pair in pairs for k in pair}
    return [(k, run) for k, run in calls if k in wanted]


def compare_calls(
    name,
    calls,
    build,
    repeat,
    *,
    atol=2e-6,
    spread=False,
    variants=None,
    comparison=None,
):
    # Optional precision variants may choose other paths. Never relax the
    # comparison for the original calls or the repeat checks for any variant.
    variants = variants or {}
    calls = list(calls)
    if comparison is not None:
        pairs = _pairs(comparison, (k for k, _ in calls))
    calls.extend(variants.items())
    if len({engine for engine, _ in calls}) != len(calls) or len(calls) < 2:
        raise ValueError("compare at least two distinctly named calls")
    # First calls include outstanding compilation. All model inputs are resident.
    first = {engine: milliseconds(run) for engine, run in calls}
    reference = "JAX" if "JAX" in first else calls[0][0]
    baseline = first[reference][1]
    for engine, (_, result) in first.items():
        if engine in variants:
            print(f"{name}, {engine} vs {reference}, {drift(baseline, result)}")
            if "JAX f32" in variants and engine != "JAX f32":
                print(
                    f"{name}, {engine} vs JAX f32, {drift(first['JAX f32'][1], result)}"
                )
        else:
            check(baseline, result, atol=atol)
    times = {engine: [] for engine in first}
    for iteration in range(1, repeat + 1):
        for engine, run in balanced(calls, iteration):
            elapsed, actual = milliseconds(run)
            times[engine].append(elapsed)
            if engine in variants:
                check(first[engine][1], actual, atol=atol)
            else:
                check(baseline, actual, atol=atol)
            del actual
    medians = {engine: statistics.median(samples) for engine, samples in times.items()}
    costs = ", ".join(
        f"{engine} {first[engine][0]:.3f}/{ms:.3f} ms ({medians[reference] / ms:.2f}x)"
        for engine, ms in medians.items()
    )
    print(
        f"{name}, {len(baseline.action)} roots, {int(baseline.visits.sum())} visits, "
        f"Rust setup {build:.3f} ms, first/median vs {reference} {costs}",
        flush=True,
    )
    if spread or comparison is not None:
        tails = {engine: p95(samples) for engine, samples in times.items()}
        if spread:
            rendered = ", ".join(f"{engine} {ms:.3f}" for engine, ms in tails.items())
            print(f"{name}, p95 over {repeat} warm calls in ms, {rendered}", flush=True)
        if comparison is not None:
            # A precision variant may take a different search path. Only
            # credit a pair whose full results matched the reference.
            summary, _, _ = comparison
            times = {**medians, **{f"p95_{k}": v for k, v in tails.items()}}
            for left, right in pairs:
                summary.record(times, left, right)
    return baseline


class Comparisons:
    """Account for exact wins and practical differences at matching boundaries.

    Evaluate both latency statistics on each paired case before aggregating.
    This keeps a slow tail visible even if all median differences are small.
    """

    def __init__(self, *, threshold=0.05):
        if not 0 <= threshold < 1:
            raise ValueError("expected a relative timing margin in [0, 1)")
        self.threshold = threshold
        self.counts = {}

    def record(self, times, left, right):
        if left not in times or right not in times:
            return
        a, b = times[left], times[right]
        tails = "p95_" + left, "p95_" + right
        paired = any(k in times for k in tails)
        if paired and not all(k in times for k in tails):
            raise ValueError("expected a p95 for both implementations")
        fields = (left, right, *tails) if paired else (left, right)
        if not all(math.isfinite(times[k]) and times[k] >= 0 for k in fields):
            raise ValueError("expected finite nonnegative latencies")
        ratio = 1 - self.threshold
        band = "left" if a < ratio * b else "right" if b < ratio * a else "close"
        counts = self.counts.setdefault((left, right), Counter())
        counts[band] += 1
        counts["pairs"] += 1
        counts["median"] += a <= b
        if paired:
            ok = times[tails[0]] <= times[tails[1]]
            counts["with_p95"] += 1
            counts["p95"] += ok
            counts["both"] += a <= b and ok

    def regressions(self, expected):
        """Fail closed on a missing measurement, including either tail."""
        if not expected:
            raise ValueError("specify at least one comparison")
        issues = []
        for (left, right), n in expected.items():
            if n < 1:
                raise ValueError("expected a positive number of cases")
            c = self.counts.get((left, right), Counter())
            if c["pairs"] != n or c["with_p95"] != n or c["both"] != n:
                issues.append(
                    f"{left} vs {right} expected={n} measured={c['pairs']} "
                    f"with_p95={c['with_p95']} median_no_slower={c['median']} "
                    f"p95_no_slower={c['p95']} both_no_slower={c['both']}"
                )
        return issues

    def report(self):
        for (left, right), c in self.counts.items():
            extra = ""
            if c["with_p95"]:
                extra = (
                    f" with_p95={c['with_p95']} p95_no_slower={c['p95']}"
                    f" both_no_slower={c['both']}"
                )
            print(
                f"pairs={c['pairs']} threshold={self.threshold:g} "
                f"faster_{left}={c['left']} close={c['close']} faster_{right}={c['right']} "
                f"median_no_slower={c['median']}{extra}",
                flush=True,
            )
