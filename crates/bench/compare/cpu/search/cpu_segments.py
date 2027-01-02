"""One-CPU, isolated A/A2/P measurement of the affine search path.

Use --jax to include a fourth, independently timed reference. Without it,
an unmeasured NumPy transition oracle checks the results after the run.
"""

import json
import os
import platform
import resource
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median

from _affine_cpu import check_bytes, parser, prepare

PHASES = (
    "prepare",
    "dispatch",
    "validate",
    "compact",
    "output",
    "pack",
    "workspace",
    "rollout",
    "decode",
    "release",
    "merge",
    "restore",
    "return",
    "readback",
)
SAMPLES = ("wall_ns", "process_cpu_ns", "nivcsw", "nvcsw", "minflt", "majflt")
PER_GROUP = {"pack", "workspace", "rollout", "decode", "release"}


def split(raw, wall):
    """Require exactly the measured inline, serial path. No imputed samples."""
    if len(raw) != 2 * len(PHASES) or not all(type(x) is int and x >= 0 for x in raw):
        raise ValueError("invalid probe response")
    ns = raw[: len(PHASES)]
    count = dict(zip(PHASES, raw[len(PHASES) :], strict=True))
    groups = count["pack"]
    expected = {k: groups if k in PER_GROUP else 1 for k in PHASES}
    expected["merge"] = groups if groups > 1 else 0
    if not groups or count != expected:
        raise ValueError(f"not a serial inline affine trace: {count}")
    if (
        wall <= 0
        or sum(ns) > wall
        or any(t != 0 and not n for t, n in zip(ns, count.values(), strict=True))
    ):
        raise ValueError(
            "segments exceed their clock or an unvisited phase accumulated time"
        )
    return ns + [wall - sum(ns)], count


class Observed:
    """Wrap only the spawned interpreter's timer. Preserve its result lifetime."""

    is_affine = True

    def __init__(self, case, lane):
        self.case = case
        self.lane = lane

    def build(self, engine, cuda, seed, *, metadata):
        import _isolated

        run = self.case.build(engine, cuda, seed, metadata=metadata)
        timed = _isolated.timed
        read = None
        if engine == "rust":
            from arbolearn_native import _native

            read = getattr(_native, "_cpu_segments", None)
            if (read is not None) != (self.lane == "P"):
                raise ValueError(f"wrong wheel for lane {self.lane}")
            if read:
                calibration = _native._cpu_segments_calibration
                metadata["empty_mark_ns"] = [calibration() / 8192 for _ in range(7)]
        metadata["affinity"] = sorted(os.sched_getaffinity(0))
        samples = metadata["sample_rows"] = []

        def observe(call):
            before = resource.getrusage(resource.RUSAGE_SELF)
            cpu = time.process_time_ns()
            elapsed, result = timed(call)
            cpu = time.process_time_ns() - cpu
            after = resource.getrusage(resource.RUSAGE_SELF)
            row = [
                elapsed,
                cpu,
                after.ru_nivcsw - before.ru_nivcsw,
                after.ru_nvcsw - before.ru_nvcsw,
                after.ru_minflt - before.ru_minflt,
                after.ru_majflt - before.ru_majflt,
            ]
            # Outside both wall and CPU intervals. Keep the result alive, as usual.
            if read:
                segments, count = split(read(), elapsed)
                if metadata.setdefault("marks", count) != count:
                    raise ValueError("the number of groups changed during timing")
                row.extend(segments)
            samples.append(row)
            return elapsed, result

        _isolated.timed = observe
        return run


def totals(rows):
    from _timing import p95

    wall, cpu, involuntary, voluntary, minor, major, *_ = zip(*rows, strict=True)
    return {
        "median_us": median(wall) / 1e3,
        "p95_us": p95(wall) / 1e3,
        "cpu_median_us": median(cpu) / 1e3,
        "cpu_p95_us": p95(cpu) / 1e3,
        "wall_minus_cpu_p95_us": p95([a - b for a, b in zip(wall, cpu, strict=True)])
        / 1e3,
        "nivcsw": sum(involuntary),
        "nvcsw": sum(voluntary),
        "minflt": sum(minor),
        "majflt": sum(major),
    }


def parts(rows, marks, calibration):
    from _timing import p95

    wall = [row[0] for row in rows]
    cutoff = p95(wall)
    # Identify the same calls by their total wall duration. Individual phase
    # P95 values refer to different calls and must never be added together.
    tail = [row for row in rows if row[0] >= cutoff]
    other = [row for row in rows if row[0] < cutoff]
    total_ns = sum(wall)
    tail_ns = sum(row[0] for row in tail)
    result = {}
    columns = PHASES + ("outside",)
    for i, label in enumerate(columns, start=len(SAMPLES)):
        series = [row[i] for row in rows]
        result[label] = {
            "median_us": median(series) / 1e3,
            "p95_us": p95(series) / 1e3,
            "median_fraction": median(row[i] / row[0] for row in rows),
            "pooled_fraction": sum(series) / total_ns,
            "tail_fraction": sum(row[i] for row in tail) / tail_ns,
            "tail_mean_us": mean(row[i] for row in tail) / 1e3,
            "rest_mean_us": mean(row[i] for row in other) / 1e3 if other else None,
        }
    return {
        "columns": result,
        "tail_count": len(tail),
        "tail_cut_ns": cutoff,
        "empty_mark_fraction_estimate": sum(marks.values())
        * median(calibration)
        / median(wall),
    }


def measure(name, case, args, affinity):
    from _isolated import worker
    from _regression.identity import check_workloads
    from _regression.paired import compare_blocks, valid_block
    from _timing import balanced
    from regression import check_outputs

    lanes = ("A", "A2", "P", "J") if args.jax else ("A", "A2", "P")
    order = [balanced(lanes, n + 1) for n in range(args.blocks)]
    blocks = {k: [] for k in lanes}
    info, arrays = {}, {}
    with ExitStack() as stack:
        calls = {}
        for lane in lanes:
            installation = {"J": None, "P": args.probe}.get(lane, args.control)
            calls[lane] = stack.enter_context(
                worker(
                    "jax" if lane == "J" else "rust",
                    Observed(case, lane),
                    None,
                    args.seed,
                    args.warmup,
                    installation,
                )
            )
        a = calls["A"].extension
        if not a.samefile(calls["A2"].extension) or a.samefile(calls["P"].extension):
            raise ValueError("expected identical A/A2 and separate P extensions")
        for one in order:
            for lane in one:
                block = calls[lane](args.repeat)
                if not valid_block(block, args.repeat):
                    raise ValueError(f"invalid timed block in lane {lane}")
                blocks[lane].append(block)
        for lane in lanes:
            info[lane], arrays[lane] = calls[lane](0)

    oracle = "J" if args.jax else "numpy"
    if not args.jax:
        with worker("numpy", case, None, args.seed, 0, args.control) as call:
            info[oracle], arrays[oracle] = call(0)
    check_workloads(name, *info.values())
    sha = info["A"]["extension_sha256"]
    if sha != info["A2"]["extension_sha256"] or sha == info["P"]["extension_sha256"]:
        raise ValueError("unexpected extension digests")
    errors = check_outputs(case, arrays["A"], arrays[oracle])
    for lane in ("P", "A2"):
        check_bytes(arrays["A"], arrays[lane], lane)

    for lane in lanes:
        record = info[lane]
        if record["affinity"] != affinity:
            raise ValueError(f"wrong CPU in {lane}")
        samples = record["sample_rows"]
        record["startup"] = samples[: args.warmup + 1]
        rows = record["sample_rows"] = samples[args.warmup + 1 :]
        if [r[0] for r in rows] != [ns for block in blocks[lane] for ns in block]:
            raise ValueError(f"timer/samples out of sync in {lane}")
        record.update(totals(rows))
        record["visits_per_second"] = case.units[1] * 1e6 / record["median_us"]
    p = info["P"]
    details = parts(p["sample_rows"], p["marks"], p["empty_mark_ns"])
    pairs = [("A2", "A"), ("P", "A"), ("P", "A2")]
    if args.jax:
        pairs.extend([("A", "J"), ("A2", "J")])
    paired = {f"{x}/{y}": compare_blocks(blocks[x], blocks[y]) for x, y in pairs}
    print(
        name,
        "groups",
        p["marks"]["pack"],
        "P50/P95 us",
        *(f"{k}={info[k]['median_us']:.1f}/{info[k]['p95_us']:.1f}" for k in lanes),
    )
    print(
        "  paired P50/P95",
        *(
            f"{k}={v['median']['median_ratio']:.4f}/{v['p95']['median_ratio']:.4f}"
            for k, v in paired.items()
        ),
    )
    print(
        "  P pooled/tail",
        *(
            f"{k}={v['pooled_fraction']:.2%}/{v['tail_fraction']:.2%}"
            for k, v in details["columns"].items()
        ),
        flush=True,
    )
    return {
        "case": case.metadata(),
        "order": order,
        "workers": info,
        "oracle": oracle,
        "max_abs_error": errors,
        "byte_identical": ["A", "A2", "P"],
        "probe": details,
        "paired": paired,
    }


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "--probe",
        required=True,
        type=Path,
        help="pip --target directory built with segments.patch",
    )
    cli.add_argument("--blocks", type=int, default=12)
    cli.add_argument("--repeat", type=int, default=41)
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--jax", action="store_true")
    cli.add_argument("--case", nargs="+", default=["uct-multi"])
    args = cli.parse_args()
    period = 4 if args.jax else 6
    if (
        args.blocks < period
        or args.blocks % period
        or args.repeat < 1
        or args.warmup < 0
    ):
        cli.error(
            f"use full {period}-block cycles, positive repeats and nonnegative warmups"
        )
    args.probe = args.probe.resolve(strict=True)
    affinity, cases = prepare(cli, args, args.case)
    start = time.monotonic()
    report = {
        "diagnostic": "single-worker inline affine, one monotonic stamp per segment",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu_affinity": affinity,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "blocks": args.blocks,
        "sample_fields": SAMPLES,
        "extra_P_fields": [s + "_ns" for s in PHASES + ("outside",)],
        "results": {},
    }
    for name, case in cases.items():
        report["results"][name] = measure(name, case, args, affinity)
        report["seconds"] = time.monotonic() - start
        # A time-limited runner can retrieve every completed, balanced case.
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(
            json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        )
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
