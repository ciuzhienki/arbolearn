"""Audit evidence retained by control workers, including older compact reports.

A summary may cover more calls than the retained final observations. Never
infer a missing sample or use a last observation as the maximum over a run.
"""

import math
import statistics

from control_groups import deferred_losses
from control_metrics import (
    ATOL,
    RTOL,
    clock_summary,
    observed_max,
    paired_diagnostics,
    scheduling_summary,
    trace_scope,
)


def same_value(actual, expected):
    # JSON preserves all digits of the original Python floats. In particular
    # an integer 1 can equal 1.0, but a boolean must never stand in for either.
    if expected is None or isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(same_value(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if isinstance(expected, str):
        return actual == expected
    return type(actual) in (int, float) and actual == expected


def check_recorded(actual, expected, field):
    """Only compare fields recorded in this version of a summary."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise TypeError(f"invalid {field}")
        if expected and expected.keys().isdisjoint(actual):
            raise ValueError(f"empty {field}")
        for key in expected.keys() & actual.keys():
            check_recorded(actual[key], expected[key], f"{field}.{key}")
    elif not same_value(actual, expected):
        raise ValueError(f"inconsistent {field}")


def check_conditions(report, case, count):
    """Check explicit limits and replay raw diagnostics when available."""
    peer = report["peer"]
    clock_limit = report.get("max_clock_spread")
    wait_limit = report.get("max_runnable_share")

    def check_limit(record, key, limit):
        # Some earlier reports retain the per-block observations but not the
        # underlying pairs of device clocks or the worker thread counters.
        if number(limit, key) >= 1:
            raise ValueError(f"invalid limit for {key}")
        if key in record and (
            len(record[key]) != count
            or any(number(v, key) > limit for v in record[key])
        ):
            raise ValueError(f"invalid {key} observations")

    if clock_limit is not None:
        clocks = case["clocks"]
        check_limit(clocks, "relative_spread", clock_limit)
        if not same_value(clocks["matched"], count) or not same_value(
            clocks["missing"], 0
        ):
            raise ValueError("unmatched clock endpoints")
    if wait_limit is not None:
        if case["scheduler"]["valid"] is not True:
            raise ValueError("invalid scheduler conditions")
        for side in ("rust", peer):
            check_limit(case["scheduler"].get(side, {}), "share", wait_limit)
    profiles = case.get("diagnostics", [])
    if isinstance(profiles, dict):
        profiles = [profiles]
    for field, source, limit, summarize in (
        ("clocks", "conditions", clock_limit, clock_summary),
        ("scheduler", "blocks", wait_limit, scheduling_summary),
    ):
        if field not in case:
            continue
        summary = case[field]
        if (
            limit is not None
            and "limit" in summary
            and not same_value(summary["limit"], limit)
        ):
            raise ValueError(f"inconsistent {field} limit")
        if any(source in profile for profile in profiles):
            threshold = summary.get("limit", limit)
            if field == "clocks" and threshold is None:
                # An unspecified legacy threshold cannot establish a match.
                observed = clock_summary(case, peer)
                expected = {
                    key: observed[key]
                    for key in ("pairs", "relative_spread", "missing")
                }
                summary = {key: summary[key] for key in expected if key in summary}
                if not summary:
                    continue
            else:
                expected = summarize(case, peer, threshold)
            check_recorded(summary, expected, field)


def check_policy(report, expected):
    """Compare all retained seed summaries against worker return differences."""
    recorded = report.get("policy")
    if "policy" not in report and not report["gates"].get("policy"):
        return
    if not isinstance(recorded, dict) or recorded.keys() != expected.keys():
        raise ValueError("incomplete policy groups")
    for key, group in recorded.items():
        if not same_value(group["seeds"], expected[key]["seeds"]):
            raise ValueError(f"invalid seed count for {key}")
        # Older compact records can carry just the group size. A present
        # sign table must cover both objectives, including a zero delta.
        if "paired" in group and set(group["paired"]) != {"mean", "start"}:
            raise ValueError(f"incomplete policy signs for {key}")
        check_recorded(group, expected[key], f"policy.{key}")


def number(value, field, *, nonnegative=True):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (nonnegative and value < 0)
    ):
        raise ValueError(f"invalid {field}")
    return value


def check_trial(report, trial):
    deferred_losses(
        trial["spec"],
        backend=trial["backend"],
        transfer=trial["model_transfer"],
        static=trial.get("jax_static", False),
        peer=trial.get("reference_engine", "rolling"),
    )
    head = trial["host_head"]
    if (
        not isinstance(head, list)
        or len(head) != 2
        or any(type(n) is not int or n <= 0 for n in head)
    ):
        raise ValueError("invalid host prediction dimensions")
    if any(
        type(trial["spec"][k]) is not int or trial["spec"][k] <= 0
        for k in ("batch", "steps")
    ):
        raise ValueError("invalid training dimensions")
    seed = trial["spec"]["seed"]
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid replay seed")
    weights = trial.get("weight_gap")
    if "weight_gap" in trial:
        if set(weights) != {"online", "target"}:
            raise ValueError("incomplete weight comparison")
        for v in weights.values():
            number(v, "weight gap")
    elif report.get("check_trace") or report["gates"].get("policy"):
        raise ValueError("missing weight comparison")
    for name in ("rust", report["peer"]):
        number(trial["setup_ns"][name], "setup duration")


def _memory_column(summary, rows, field, *, cpu):
    """Reconcile a worker's maximum with the measurements still on file."""
    total = summary.get(field)
    values = [row.get(field) for row in rows]
    for value in [total, *values]:
        if value is not None:
            number(value, field)
            if cpu and field == "gpu_resident_mib":
                raise ValueError("GPU residency reported for a CPU worker")
    # A missing key in an older report can hide a larger reading. An
    # explicit null records that the worker could not observe the counter.
    known = sum(field in row for row in rows)
    if field in summary:
        peak = observed_max(values)
        if known == len(rows) and not same_value(total, peak):
            raise ValueError(f"inconsistent worker maximum for {field}")
        if peak is not None and (total is None or total < peak):
            raise ValueError(f"worker maximum below a retained {field} reading")
    count = sum(x is not None for x in values) if known else None
    return values, count


def memory_evidence(report, trial):
    """Check each worker counter at its own scope, once per trial."""
    fresh = report["pair_unit"] == "process"
    summary = trial["memory"]
    # Persistent workers supply one observation regardless of block count.
    samples = (
        [start.get("memory", {}) for start in trial["starts"]] if fresh else [summary]
    )
    cpu = trial["backend"] == "cpu"
    peer = report["peer"]
    workers = {name: [s.get(name, {}) for s in samples] for name in ("rust", peer)}
    results = []
    for field in (
        "peak_mib",
        "resident_mib",
        "anonymous_mib",
        "anon_huge_mib",
        "gpu_resident_mib",
    ):
        (native, rust_count), (other, peer_count) = (
            _memory_column(summary[name], rows, field, cpu=cpu)
            for name, rows in workers.items()
        )
        if cpu and field == "gpu_resident_mib":
            continue
        paired = [
            (x, y)
            for x, y in zip(native, other, strict=True)
            if x is not None and y is not None
        ]
        no_detail = rust_count is None and peer_count is None
        recorded = rust_count is not None and peer_count is not None
        ratio = None
        if no_detail and all(field not in summary[name] for name in workers):
            status = "unrecorded"
        elif not fresh:
            status = "shared_process"
        elif no_detail:
            status = "summary_only"
        elif len(paired) != len(samples):
            status = "incomplete"
        elif any(x == 0 or y == 0 for x, y in paired):
            status = "zero"
        else:
            status = "paired"
            ratio = statistics.median(x / y for x, y in paired)
        results.append(
            {
                "metric": field,
                "scope": "worker_high_water" if field == "peak_mib" else "after_both",
                "workers_per_side": len(samples),
                "rust_observed": rust_count,
                "peer_observed": peer_count,
                "paired_observed": len(paired) if recorded else None,
                "rust_max_mib": summary["rust"].get(field),
                "peer_max_mib": summary[peer].get(field),
                "paired_ratio": ratio,
                "status": status,
            }
        )
    return results


def check_outputs(report, trial, op):
    """Recheck only the trace portions that the live comparison constrains."""
    case = trial[op]
    steps = trial["spec"]["steps"] if op == "train" else 0
    check_values, loss_count = trace_scope(steps, report.get("check_trace", False))
    sides = case["rust"], case[report["peer"]]
    gap = case["gap"]
    for field in ("max_abs_q", "max_abs_loss", "first_loss", "last_loss"):
        if field in gap:
            number(gap[field], field)
    for side in sides:
        for field in ("first_ns", "max_repeat_delta", "max_loss_repeat_delta"):
            if field in side:
                number(side[field], field)
        for field in ("mean", "start", "q_rmse"):
            number(side["quality"][field], field, nonnegative=field == "q_rmse")

    def checked(left, right, key, count):
        delta = 0
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            for value in (x, y):
                number(value, key, nonnegative=key == "max_abs_loss")
            diff = abs(x - y)
            if i < count and diff > ATOL + RTOL * abs(y):
                raise ValueError(f"failed {op} comparison for {key}")
            delta = max(delta, diff)
        return delta

    def bound(key, observed):
        if observed > gap[key] or (report["blocks"] == 1 and observed != gap[key]):
            raise ValueError(f"inconsistent {op} {key}")

    # Summary-only reports predate the stored columns. Once either arm
    # supplies a column, both must contain it with compatible dimensions.
    if any("values" in side for side in sides):
        rows, width = trial["host_head"]
        left, right = (side["values"] for side in sides)
        if len(left) != rows or len(right) != rows:
            raise ValueError("wrong number of predictions")
        maximum = 0
        for a, b in zip(left, right, strict=True):
            if not 0 < len(a) <= width or len(a) != len(b):
                raise ValueError("inconsistent legal action counts")
            observed = checked(a, b, "max_abs_q", len(a) if check_values else 0)
            maximum = max(maximum, observed)
        bound("max_abs_q", maximum)
    if any("losses" in side for side in sides):
        left, right = (side["losses"] for side in sides)
        if len(left) != steps or len(right) != steps:
            raise ValueError("wrong number of losses")
        if steps:
            bound("max_abs_loss", checked(left, right, "max_abs_loss", loss_count))
            for key, i in (("first_loss", 0), ("last_loss", -1)):
                if key in gap:
                    bound(key, abs(left[i] - right[i]))


def clock_rows(report):
    """Recompute clock checks without publishing any rejected timings."""
    peer = report["peer"]
    limit = number(report["max_clock_spread"], "clock limit")
    if limit >= 1 or not report["results"]:
        raise ValueError("expected a bounded clock check with results")
    failures = []
    for name, trial in report["results"].items():
        for op in ("train", "infer"):
            case = trial[op]
            clocks = clock_summary(case, peer, limit)
            check_recorded(case["clocks"], clocks, "clocks")
            if not same_value(report["blocks"], clocks["pairs"]):
                raise ValueError("inconsistent number of clock pairs")
            _, samples = paired_diagnostics(case, peer, "conditions")
            if clocks["matched"] != clocks["pairs"]:
                failures.append(f"{name}/{op}")
            row = {
                "case": name,
                "op": op,
                "peer": peer,
                **{k: clocks[k] for k in ("pairs", "limit", "matched", "missing")},
                "max_spread": observed_max(clocks["relative_spread"]),
            }
            for side, endpoints in zip(("rust", "peer"), samples, strict=True):
                mhz = [
                    value
                    for pair in endpoints
                    for key in ("sm_mhz_before", "sm_mhz_after")
                    if type(value := pair.get(key)) is int and value > 0
                ]
                row[f"{side}_min_mhz"] = min(mhz, default=None)
                row[f"{side}_max_mhz"] = max(mhz, default=None)
            yield row
    if sorted(report["clock_mismatches"]) != sorted(failures):
        raise ValueError("inconsistent clock mismatch list")
