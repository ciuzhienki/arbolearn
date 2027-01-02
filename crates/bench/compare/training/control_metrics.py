"""Shared measures for live control comparisons and offline report checks."""

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _regression.paired import compare_blocks, interval, sign_probability

RTOL = 5e-5
ATOL = 5e-6


def observed_max(values):
    """Keep an entirely unavailable counter distinct from zero."""
    return max((v for v in values if v is not None), default=None)


def trace_scope(steps, check_trace):
    """Check predictions after one update and the entire trace when requested."""
    return check_trace or steps <= 1, steps if check_trace else min(2, steps)


def paired_diagnostics(case, peer, field):
    """Keep the same order for persistent and independently launched pairs."""
    profiles = case.get("diagnostics", [])
    independent = isinstance(profiles, list)
    if not independent:
        profiles = [profiles]
    names = ("rust", peer)
    timings = [case[name]["blocks_ns"] for name in names]
    n = len(timings[0])
    # A list contains one independent process pair per entry. Check
    # alignment before flattening. A missing observation in one pair
    # cannot be supplied by an extra observation in another.
    samples = [[], []]
    for profile in profiles:
        for name, rows in zip(names, samples, strict=True):
            batch = profile.get(field, {}).get(name, [])
            if independent and len(batch) > 1:
                raise ValueError(f"{field} do not match paired blocks")
            rows.extend(batch)
    if not any(samples):
        samples = [[{}] * n for _ in names]
    elif independent and len(profiles) != n:
        raise ValueError(f"{field} do not match paired blocks")
    if not n or any(len(rows) != n for rows in samples + timings):
        raise ValueError(f"{field} do not match paired blocks")
    return timings, samples


def thread_demand(threads):
    """Keep request counters and the scheduling gate on the same summation path."""

    def total(key):
        def counter(thread):
            value = thread[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid thread {key}")
            return value

        return sum(map(counter, threads))

    cpu = total("cpu_ms")
    wait = total("runnable_ms")
    return cpu, wait, wait / (wait + cpu) if wait + cpu else None


def scheduling_summary(case, peer, limit=None):
    """Fraction of runnable demand spent waiting, grouped by request.

    The scheduler accounts for all live worker threads, including work outside
    the timer. Its counters can overlap. Do not subtract them from wall time.
    """
    _, samples = paired_diagnostics(case, peer, "blocks")
    result = {"limit": limit, "valid": True}
    for name, blocks in zip(("rust", peer), samples, strict=True):
        shares = [thread_demand(threads)[2] for threads in blocks]
        observed = [s for s in shares if s is not None]
        peak = max(observed, default=None)
        result[name] = {
            "share": shares,
            "missing": len(shares) - len(observed),
            "max": peak,
            "median": statistics.median(observed) if observed else None,
        }
        if limit is not None and (len(shares) != len(observed) or peak > limit):
            result["valid"] = False
    return result


def clock_summary(case, peer, limit=0.0):
    """Endpoint checks are descriptive. Never select blocks for inference."""
    timings, samples = paired_diagnostics(case, peer, "conditions")
    n = len(timings[0])
    spreads = []
    selected = []
    for i, pair in enumerate(zip(*samples, strict=True)):
        readings = [
            side.get(key) for side in pair for key in ("sm_mhz_before", "sm_mhz_after")
        ]
        if any(type(x) is not int or x <= 0 for x in readings):
            spreads.append(None)
            continue
        high = max(readings)
        spread = (high - min(readings)) / high
        spreads.append(spread)
        if spread <= limit:
            selected.append(i)
    ratios = {}
    if selected:
        matched = compare_blocks(*[[rows[i] for i in selected] for rows in timings])
        ratios = {k: v["median_ratio"] for k, v in matched.items()}
    return {
        "scope": "endpoints_only",
        "window": "worker_request",
        "pairs": n,
        "relative_spread": spreads,
        "limit": limit,
        "missing": spreads.count(None),
        "matched": len(selected),
        "matched_ratios": ratios,
    }


def policy_summary(trials, peer="jax"):
    """A paired outcome per independent seed, never per timing repeat."""
    groups = {}
    for t in trials:
        key = "-".join(t["spec"][k] for k in ("task", "method"))
        groups.setdefault(key, []).append(t["train"])
    summary = {}
    for group, rows in groups.items():
        paired = {}
        report = {"seeds": len(rows), "paired": paired}
        for name in ("mean", "start", "q_rmse"):
            deltas = [
                row["rust"]["quality"][name] - row[peer]["quality"][name]
                for row in rows
            ]
            change = {
                "mean_delta": math.fsum(deltas) / len(rows),
                "median_delta": float(statistics.median(deltas)),
                "median_interval": interval(deltas),
                "min_delta": min(deltas),
                "max_delta": max(deltas),
            }
            # A small Q error may be meaningful only when it changes the
            # greedy policy. Report the error in its own units.
            if name == "q_rmse":
                report[name] = change
            else:
                losses = sum(d < 0.0 for d in deltas)
                change.update(
                    worse=losses,
                    better=sum(d > 0.0 for d in deltas),
                    p=sign_probability(losses, len(rows)),
                )
                paired[name] = change
        summary[group] = report
    return summary
