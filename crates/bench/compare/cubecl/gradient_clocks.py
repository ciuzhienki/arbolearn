"""Sample SM clocks around gradient_timing blocks from a single GPU test.

Pass the test command after -- with --ignored --nocapture --test-threads=1.
Invalid or unpaired timing blocks fail even if the child exits successfully.
Clock coverage only measures sampling cadence.
Interleaved fits share one clock window per pair. Its samples cannot identify the SM clock during any individual fit.
For full fits, --fit-summary saves the median of the block metrics for each workload and group size. Each ratio divides a recorded value by its eager peer.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left, bisect_right
from itertools import pairwise
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _isolated import sm_clock
from _timing import p95


def stamp():
    before = time.monotonic_ns()
    return time.time_ns(), [before, time.monotonic_ns()]


def sample(read_clock):
    start, before = stamp()
    mhz = read_clock()
    end, after = stamp()
    return {
        "start_unix_ns": start,
        "start_monotonic_ns": before,
        "end_unix_ns": end,
        "end_monotonic_ns": after,
        "sm_mhz": mhz,
    }


def capture(command, period):
    # A temporary file keeps slow reads and full pipes off the sampling path.
    samples = []
    with (
        tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as output,
        sm_clock(True) as read_clock,
    ):
        if read_clock:
            samples.append(sample(read_clock))
        with subprocess.Popen(command, stdout=output) as process:
            if read_clock:
                while process.poll() is None:
                    deadline = samples[-1]["start_monotonic_ns"][0] + period
                    try:
                        process.wait(
                            timeout=max(0, deadline - time.monotonic_ns()) / 1e9
                        )
                    except subprocess.TimeoutExpired:
                        samples.append(sample(read_clock))
                samples.append(sample(read_clock))
            else:
                process.wait()
        output.seek(0)
        return process.returncode, output.read(), samples


def consistent_clock(samples):
    """Require a common Unix-minus-monotonic offset for all clock reads.

    A backward wall-clock step smaller than a polling interval can leave the
    Unix timestamps in order. Bracket each timestamp to catch that case too.
    """
    low = high = None
    previous = 0
    for row in samples:
        for edge in ("start", "end"):
            unix = row[f"{edge}_unix_ns"]
            left, right = row[f"{edge}_monotonic_ns"]
            low = unix - right if low is None else max(low, unix - right)
            high = unix - left if high is None else min(high, unix - left)
            if not previous <= left <= right or low > high:
                return False
            previous = right
    return True


def mhz(row):
    value = row["sm_mhz"]
    return value if type(value) is int and value > 0 else None


def window(samples, record, rule, issues):
    """Use complete reads for the two brackets and the in-block range."""
    before = after = None
    span, inside = [], []
    if not issues:
        start, end = record["start_unix_ns"], record["end_unix_ns"]
        i = bisect_right(samples, start, key=lambda s: s["end_unix_ns"]) - 1
        j = bisect_left(samples, end, key=lambda s: s["start_unix_ns"])
        before = i if i >= 0 else None
        after = j if j < len(samples) else None
        span = samples[max(i, 0) : j + 1]
        inside = [
            s["sm_mhz"]
            for s in samples[i + 1 : j]
            if start <= s["start_unix_ns"] and s["end_unix_ns"] <= end and mhz(s)
        ]
    valid = [s for s in span if mhz(s) is not None]
    # Bound each gap from the earliest possible read to the latest next read.
    gap = max(
        (b["end_unix_ns"] - a["start_unix_ns"] for a, b in pairwise(valid)),
        default=None,
    )
    if not issues:
        if before is None or after is None:
            issues.append("missing_bracket")
        if len(valid) != len(span):
            issues.append("missing_mhz")
        if len(inside) < rule["min_inside"]:
            issues.append("too_few_inside")
        if gap is not None and gap > rule["max_gap_ns"]:
            issues.append("long_gap")
    return {
        "before_index": before,
        "after_index": after,
        "sm_mhz_before": mhz(samples[before]) if before is not None else None,
        "sm_mhz_after": mhz(samples[after]) if after is not None else None,
        "inside": len(inside),
        "sm_mhz_min": min(inside, default=None),
        "sm_mhz_max": max(inside, default=None),
        "max_gap_ns": gap,
        "covered": not issues,
        "issues": issues,
    }


FIT_FIELDS = ("width", "rate", "steps", "group_steps", "loss_reads")
FIT_ERRORS = ("loss_max_abs", "weight_max_abs")
FIT_SETUP = ("shared_setup_ns", "capture_ns", "first_fit_ns")
FIT_TAGS = (*FIT_FIELDS, *FIT_ERRORS, *FIT_SETUP, "operation", "order", "warmups")


def positive(x):
    return type(x) is int and 0 < x < 2**64


def valid_fit(row):
    """The two learners share a resident setup and return one vector per fit."""
    steps, size = row.get("steps"), row.get("group_steps")
    capture, order = row.get("capture_ns"), row.get("order")
    rate = row.get("rate")
    counts = ("width", "warmups", "shared_setup_ns", "first_fit_ns", "loss_reads")
    # Rust stores errors and applies the learning rate in single precision.
    f32_max = float.fromhex("0x1.fffffep127")
    return (
        row.get("operation") == "fit"
        and all(positive(row.get(k)) for k in counts)
        and positive(steps)
        and positive(size)
        and steps % size == 0
        and row["loss_reads"] == 1
        and type(order) is int
        and order in (0, 1)
        and type(capture) is int
        and (positive(capture) if row["recorded"] else capture == 0)
        and row["setup_ns"] == row["shared_setup_ns"] + capture
        and type(rate) in (int, float)
        and 2**-150 < rate <= f32_max
        and all(
            type(row.get(k)) in (int, float) and 0 <= row[k] <= f32_max
            for k in FIT_ERRORS
        )
    )


def pairing_issues(records):
    """Require one eager and one recorded block per workload and round."""
    if not records:
        yield "no timing blocks"
    pairs, setups = {}, {}
    for i, row in enumerate(records):
        model, rows = row.get("model"), row.get("rows")
        separate, recorded = row.get("separate"), row.get("recorded")
        index, setup = row.get("round"), row.get("setup_ns")
        if not (
            isinstance(model, str)
            and model.strip()
            and positive(rows)
            and type(separate) is bool
            and type(recorded) is bool
            and type(index) is int
            and index >= 0
            and positive(setup)
        ):
            yield f"invalid timing metadata in block {i}"
            continue
        workload = (model, rows, separate)
        fit = any(field in row for field in FIT_TAGS)
        if fit:
            if not valid_fit(row):
                yield f"invalid fit metadata in block {i}"
                continue
            workload += tuple(row[k] for k in FIT_FIELDS)
            signature = tuple(row[k] for k in FIT_SETUP)
            if setups.setdefault((workload, recorded), signature) != signature:
                yield f"changed fit setup in block {i}"
        key = (*workload, index)
        arms = pairs.setdefault(key, {})
        if recorded in arms:
            yield f"duplicate timing block {i} for {key}"
            continue
        if fit:
            peer = arms.get(not recorded)
            if row["order"] != len(arms) or (peer is not None and peer != i - 1):
                yield f"unexpected fit order in block {i}"
            if (
                peer is not None
                and records[peer]["shared_setup_ns"] != row["shared_setup_ns"]
            ):
                yield f"mismatched resident setup in block {i}"
        arms[recorded] = i
    for key, arms in pairs.items():
        if len(arms) != 2:
            yield f"missing {'eager' if True in arms else 'recorded'} block for {key}"


def timing_checks(records):
    """Recheck raw windows even when reading a previously accepted report."""
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("expected timing records")
    issues = list(pairing_issues(records))
    # One protocol per trace. Only adjacent full fits can share a window.
    stride = 2 if any("interleaved" in r for r in records) else 1
    stable = True
    previous = 0
    errors = []
    for i in range(0, len(records), stride):
        rows = records[i : i + stride]
        record = rows[0]
        start = record.get("start_unix_ns")
        end = record.get("end_unix_ns")
        problem = None
        if not all(
            positive(r.get(k)) for r in rows for k in ("start_unix_ns", "end_unix_ns")
        ):
            problem = "missing_window"
        elif stride == 2 and (
            len(rows) != 2
            or any(
                r.get("interleaved") is not True or r.get("operation") != "fit"
                for r in rows
            )
            or rows[1]["start_unix_ns"] != start
            or rows[1]["end_unix_ns"] != end
            or rows[1].get("warmups") != record.get("warmups")
        ):
            problem = "invalid_interleaved_pair"
        else:
            # Keep Rust's output order so a clock discontinuity remains visible.
            if not previous <= start < end:
                stable = False
                if record.get("operation") == "fit":
                    problem = "out_of_order_fit"
            previous = end
            vectors = [r.get("times_ns") for r in rows]
            if any(
                not isinstance(times, list)
                or len(times) != 64
                or not all(map(positive, times))
                for times in vectors
            ):
                problem = "invalid_step_times"
            elif sum(map(sum, vectors)) > end - start:
                problem = "window_shorter_than_steps"
        if problem:
            issues.append(f"block {i} has {problem}")
        errors.extend([problem] * len(rows))
    return issues, errors, stable


def analyze(records, samples, period):
    rule = {"min_inside": 2, "max_gap_ns": 2 * period}
    # Check timing data even when no clock reader was available.
    timing_issues, errors, ordered = timing_checks(records)
    stable = consistent_clock(samples) and ordered
    results = []
    for record, problem in zip(records, errors, strict=True):
        issues = [problem] if problem else []
        if not stable:
            issues.append("clock_discontinuity")
        if not samples:
            issues.append("no_samples")
        clocks = window(samples, record, rule, issues)
        results.append(record | {"clocks": clocks})
    return {
        "interval_ns": period,
        "coverage_rule": rule,
        "clock_consistent": stable if samples else None,
        "timing_issues": timing_issues,
        "samples": samples,
        "results": results,
    }


def fit_summary(report):
    """Summarize complete fits only. Ratios are recorded over eager per round.

    Give every block equal weight, even where clock sampling was incomplete.
    Throughput uses each arm's own measured time. For alternating fits this describes the mixed run and cannot establish sustained standalone rates.
    """
    # Archived reports may predate the extra fit checks.
    if (
        report.get("timing_issues") != []
        or report.get("returncode")
        or report.get("malformed")
        or timing_checks(report.get("results"))[0]
    ):
        raise ValueError("incomplete or invalid timing report")
    fields = ("model", "rows", "separate", *FIT_FIELDS)
    interleaved = report["results"][0].get("interleaved") is True
    groups = {}
    for row in report["results"]:
        if row.get("operation") == "fit":
            key = tuple(row[k] for k in fields)
            groups.setdefault(key, {}).setdefault(row["round"], {})[row["recorded"]] = (
                row
            )
    summaries = []
    for key, rounds in groups.items():
        stats = dict(zip(fields, key, strict=True))
        if interleaved:
            stats["interleaved"] = True
        pairs = []
        for index, arms in rounds.items():
            pair = {"round": index, "recorded_first": arms[True]["order"] == 0}
            for recorded, row in arms.items():
                times = row["times_ns"]
                rate = 1e9 * len(times) / sum(times)
                pair["recorded" if recorded else "eager"] = {
                    "median_ns": median(times),
                    "p95_ns": p95(times),
                    "fits_per_second": rate,
                    "rows_per_second": rate * row["steps"] * row["rows"],
                }
            for metric in ("median", "p95"):
                field = f"{metric}_ns"
                pair[f"{metric}_ratio"] = pair["recorded"][field] / pair["eager"][field]
            clocks = [r.get("clocks") for r in arms.values()]
            if any(
                not isinstance(c, dict) or type(c.get("covered")) is not bool
                for c in clocks
            ):
                raise ValueError("invalid fit clock coverage")
            if interleaved:
                if clocks[0] != clocks[1]:
                    raise ValueError("inconsistent clocks in a shared window")
                clocks = clocks[:1]
            pair["covered"] = all(c["covered"] for c in clocks)
            if pair["covered"]:
                values = [
                    c.get(f"sm_mhz_{k}")
                    for c in clocks
                    for k in ("before", "after", "min", "max")
                ]
                if not all(map(positive, values)):
                    raise ValueError("invalid fit clock samples")
                pair["clock_spread"] = (max(values) - min(values)) / max(values)
            pairs.append(pair)
        for arm in ("recorded", "eager"):
            stats[arm] = {k: median(p[arm][k] for p in pairs) for k in pairs[0][arm]}
        for metric in ("median_ratio", "p95_ratio"):
            stats[metric] = median(p[metric] for p in pairs)
        for field in FIT_ERRORS:
            stats[field] = max(
                r[field] for arms in rounds.values() for r in arms.values()
            )
        stats["covered_pairs"] = sum(p["covered"] for p in pairs)
        stats["pairs"] = pairs
        summaries.append(stats)
    return summaries


def parse(output):
    records, malformed = [], []
    for line in output.splitlines():
        # The Rust test runner can prefix the first line with a test name.
        _, marker, payload = line.partition("gradient_timing ")
        if marker:
            try:
                row = json.loads(payload)
                if not isinstance(row, dict) or "clocks" in row:
                    raise ValueError
                json.dumps(row, allow_nan=False)
                records.append(row)
            except ValueError:
                malformed.append(line)
    return records, malformed


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json", type=Path, required=True)
    cli.add_argument(
        "--fit-summary",
        type=Path,
        help="also write paired full-fit metrics to a separate JSON file",
    )
    cli.add_argument(
        "--interval-ms",
        type=int,
        default=10,
        help="target period in ms (default 10). Coverage requires two interior samples, both brackets, no missing reads and gaps at most twice this period",
    )
    argv = sys.argv[1:] if argv is None else argv
    split = argv.index("--") if "--" in argv else len(argv)
    args = cli.parse_args(argv[:split])
    command = argv[split + 1 :]
    if args.interval_ms <= 0 or not command:
        cli.error("expected a positive interval and a test command after --")
    if args.fit_summary and (
        args.fit_summary.resolve() == args.json.resolve()
        or (
            args.json.exists()
            and args.fit_summary.exists()
            and args.json.samefile(args.fit_summary)
        )
    ):
        cli.error("the fit summary needs a separate path")
    period = args.interval_ms * 1_000_000
    args.json.parent.mkdir(parents=True, exist_ok=True)
    status, output, samples = capture(command, period)
    records, malformed = parse(output)
    report = analyze(records, samples, period)
    report.update(command=command, returncode=status, malformed=malformed)
    args.json.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    windows = report["results"]
    unit = "blocks"
    if not report["timing_issues"] and records[0].get("interleaved") is True:
        windows = windows[::2]
        unit = "shared windows"
    covered = sum(r["clocks"]["covered"] for r in windows)
    print(
        f"{covered}/{len(windows)} {unit} covered, {len(samples)} samples in {args.json}"
    )
    if status or malformed:
        sys.stderr.write(output)
        return status or 2
    if report["timing_issues"]:
        print(report["timing_issues"][0], file=sys.stderr)
        return 2
    if args.fit_summary:
        summary = fit_summary(report)
        if not summary:
            print("no full-fit timing pairs", file=sys.stderr)
            return 2
        args.fit_summary.parent.mkdir(parents=True, exist_ok=True)
        args.fit_summary.write_text(
            json.dumps(summary, allow_nan=False) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
