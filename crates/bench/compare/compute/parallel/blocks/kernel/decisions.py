"""Recheck every quality gate from the aggregate errors of each chain."""

import csv
import gzip
import math
from collections import defaultdict
from fractions import Fraction
from functools import cache
from statistics import fmean, stdev

from plan import BATCHES, HORIZONS, PAGES, case, require

COUNT = 1024
COST = COUNT * (32 + 2048 + 256) + math.comb(COUNT, 2)
ALPHA = (Fraction(1, 20) - Fraction(COST, 1 << 64)) / 18
GRID = 10**8
METHODS = ("full", "newton", "jacobi")
FLAGS = [
    "invalid",
    "strict_failed",
    "policy_failed",
    "reference_strict",
    "reference_policy",
    "probability_ok",
    "strict",
    "policy",
    "reference_calibrated",
]
INTS = [
    "page",
    "horizon",
    "batch",
    "chain",
    "reversals",
    "serial_ties",
    "changed",
    "ties",
    "loss_time",
    "loss_state",
    "near",
    "uncertain",
    "bit_differences",
    "endpoints",
    "reference_uncertain",
]
BOUNDS = {
    "value_bound",
    "execution_bound",
    "gap_bound",
    "reference_value_bound",
    "reference_return_bound",
    "reference_gap_bound",
}
ALLOWED = {"checked", "unbounded"}


@cache
def limit(misses):
    """First point on an eight-place grid at or above the exact upper limit."""
    require(0 <= misses <= COUNT, "failure count")
    if misses == COUNT:
        return 1.0
    den = GRID**COUNT * ALPHA.numerator
    coeff = [math.comb(COUNT, j) for j in range(misses + 1)]
    low, high = 0, GRID
    while low + 1 < high:
        p = (low + high) // 2
        q = GRID - p
        scale, n = 1, 1
        for c in coeff[1:]:
            scale *= p
            n = q * n + c * scale
        if n * q ** (COUNT - misses) * ALPHA.denominator <= den:
            high = p
        else:
            low = p
    return high / GRID


def check(row):
    """Separate an observed miss and a certificate too loose to guarantee a pass."""
    r = {}
    for key, x in row.items():
        if key in {"method", "status", "path"}:
            r[key] = x
        elif key in FLAGS:
            require(x in ("0", "1"), key)
            r[key] = int(x)
        elif key in INTS:
            require(x.isascii() and x.isdecimal(), key)
            r[key] = int(x)
        else:
            v = float(x)
            require(math.isfinite(v) or (key in BOUNDS and v == math.inf), key)
            r[key] = v
    h, b, j = r["horizon"], r["batch"], r["chain"]
    lab, f, inv = case(r["page"], j)
    r.update(label=lab, family=f, inverse=inv)
    require(h in HORIZONS and b in BATCHES and j < b, "quality shape")
    require(r["status"] in ALLOWED and not r["invalid"], "invalid solution")
    require((r["status"] == "checked") == math.isfinite(r["value_bound"]), "unbounded")
    require(all(r[k] >= 0.0 for k in BOUNDS), "negative bound")
    require(
        r["loss_time"] < h
        and r["loss_state"] < 2
        and r["near"] <= r["changed"] <= 2 * h,
        "counts",
    )
    require(r["bit_differences"] <= 6 * h and r["endpoints"] <= 2 * h, "bit counts")
    require(0 <= r["serial_error"] <= 1e-8 and r["regret"] >= -1e-8, "reference")
    require(
        abs(r["hard"] - r["serial"] - r["root"] - r["regret"]) < 1e-9, "replayed payoff"
    )
    execution = max(r["gain"], r["loss"])
    r["error"] = execution
    measured = (
        not r["changed"]
        and r["value_error"] <= 1e-4
        and execution <= 1e-4
        and r["probability_error"] <= 1e-5
    )
    u = math.nextafter(1e-4, 0.0)
    v = math.nextafter(h / 10000.0, 0.0)
    strict = (
        not r["uncertain"]
        and r["probability_ok"]
        and max(r["value_bound"], r["execution_bound"]) <= u
    )
    passed = measured and strict
    policy = execution <= h / 1e4 and r["execution_bound"] <= v
    require((passed, policy) == (r["strict"], r["policy"]), "threshold flag")
    require((not passed) == r["strict_failed"], "strict gate")
    require((not policy) == r["policy_failed"], "return gate")
    control = (
        not r["reference_uncertain"]
        and r["reference_calibrated"]
        and max(r["reference_value_bound"], r["reference_return_bound"]) <= u
    )
    require(
        (control, r["reference_return_bound"] <= v)
        == (r["reference_strict"], r["reference_policy"]),
        "reference proof",
    )
    require(r["path"] in {"Prepared", "RepeatedScaled", "Scaled"}, "arithmetic path")

    def add(a, b):
        return math.nextafter(a + b, math.inf)

    require(
        r["value_error"] <= add(r["value_bound"], r["reference_value_bound"])
        and r["gap_error"] <= add(r["gap_bound"], r["reference_gap_bound"])
        and execution
        <= add(
            add(r["execution_bound"], r["reference_value_bound"]),
            256 * 2**-52 * (h + 1) ** 2,
        )
        and (r["uncertain"] or r["reference_uncertain"] or not r["changed"])
        and (
            not (r["probability_ok"] and r["reference_calibrated"])
            or r["probability_error"] <= math.nextafter(2e-5, math.inf)
        ),
        "certificate conflict",
    )
    require(
        all(
            r[k] >= 0
            for k in (
                "value_error",
                "gap_error",
                "probability_error",
                "worst_gap",
                "remaining",
            )
        )
        and 0 <= execution
        and r["probability_error"] <= 1,
        "error magnitude",
    )
    r["observed_strict"] = not measured
    r["observed_policy"] = execution > h / 10000.0
    return r


def quality(path, auditable):
    grouped = defaultdict(list)
    with gzip.open(path, "rt", encoding="ascii") as f:
        stream = iter(csv.DictReader(f, delimiter="\t"))
        for h, b, p, name in auditable:
            for j in range(b):
                item = next(stream, None)
                require(item is not None, "missing chain")
                r = check(item)
                actual = (r["horizon"], r["batch"], r["page"], r["method"], r["chain"])
                require(actual == (h, b, p, name, j), "chain order")
                grouped[h, b, name].append(r)
        require(next(stream, None) is None, "extra chain")
    for h in HORIZONS:
        truth = grouped[h, COUNT, "full"]
        key = [
            "label",
            "family",
            "inverse",
            "prior",
            "immediate",
            "myopic",
            "serial",
            "hard",
            "serial_error",
            "path",
            "reversals",
            "serial_ties",
            "reference_value_bound",
            "reference_return_bound",
            "reference_gap_bound",
            "reference_strict",
            "reference_policy",
            "reference_uncertain",
            "reference_calibrated",
        ]
        for method in METHODS:
            items = grouped[h, COUNT, method]
            require(len(items) == COUNT * len(PAGES), "coverage")
            for r, t in zip(items, truth, strict=True):
                require(all(r[k] == t[k] for k in key), "mismatched references")
    return grouped


def labels(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["label"]].append(r)
    return out


def failures(rows, kind):
    clusters = labels(rows)
    require(
        len(clusters) == COUNT and all(len(v) == 6 for v in clusters.values()), "groups"
    )
    missed = {r["label"] for r in rows if r[kind + "_failed"]}
    actual = {r["label"] for r in rows if r["observed_" + kind]}
    return {
        "failed": len(missed),
        "observed": len(actual),
        "proof_only": len(missed - actual),
        "limit": limit(len(missed)),
    }


def summarize(rows):
    roots = [r["root"] for r in rows]
    ns = len(rows)

    def total(k):
        return sum(r[k] for r in rows)

    def peak(k):
        return max(r[k] for r in rows)

    def mean(k):
        return fmean(r[k] for r in rows)

    return {
        "chains": ns,
        "strict": total("strict_failed"),
        "observed_strict": total("observed_strict"),
        "policy": total("policy_failed"),
        "observed_policy": total("observed_policy"),
        "unbounded": sum(r["status"] == "unbounded" for r in rows),
        "uncertain": total("uncertain"),
        "wrong_chains": sum(bool(r["changed"]) for r in rows),
        "changed": total("changed"),
        "hit": 1 - total("changed") / (2 * rows[0]["horizon"] * ns),
        "near": total("near"),
        "ties": total("ties"),
        "worst_gap": peak("worst_gap"),
        "max_value": peak("value_error"),
        "max_probability": peak("probability_error"),
        "max_gap": peak("gap_error"),
        "max_execution": peak("error"),
        "worst_loss": peak("loss"),
        "per_remaining": peak("remaining"),
        "delta": fmean(roots),
        "regret": mean("regret"),
        "lower": sum(x < 0 for x in roots),
        "root_loss_over_0.0001": sum(x < -1e-4 for x in roots),
        "worst_delta": min(roots),
        "greedy_delta": mean("greedy_delta"),
        "mode_delta": mean("mode_delta"),
        "changed_fields": total("bit_differences"),
    }


def exceptions(h, name, rows):
    """List just the misses of the two nominated targets, at the primary horizon."""
    if h != 2048 or name not in ("newton", "jacobi"):
        return
    target = "strict" if name == "newton" else "policy"
    for r in rows:
        if r[target + "_failed"]:
            yield {
                "method": name,
                "target": target,
                "index": r["label"] + 256,
                "reason": "measured" if r["observed_" + target] else "bound_only",
                **{
                    k: r[k]
                    for k in (
                        "family",
                        "inverse",
                        "page",
                        "chain",
                        "root",
                        "changed",
                        "value_error",
                        "probability_error",
                        "error",
                        "execution_bound",
                        "value_bound",
                        "probability_ok",
                        "uncertain",
                    )
                },
            }


def tables(groups):
    combined, other, settings, extremes, goals, controls = [], [], [], [], [], []
    misses, prefixes = [], []
    for (h, b, name), rows in groups.items():
        point = {"h": h, "method": name}
        if name not in METHODS:
            other.append({**point, "b": b, **summarize(rows)})
            continue
        require(b == COUNT, "reference batch")
        misses.extend(exceptions(h, name, rows))
        for n in BATCHES:
            subset = [r for r in rows if r["chain"] < n]
            require(len(subset) == n * len(PAGES), "prefix size")
            prefixes.append({**point, "b": n, **summarize(subset)})
        by_label = labels(rows)
        means = [fmean(r["root"] for r in group) for group in by_label.values()]
        combined.append(
            {**point, **summarize(rows), "se": stdev(means) / math.sqrt(len(means))}
        )
        for kind in ("strict", "policy"):
            goals.append({**point, "target": kind, **failures(rows, kind)})
        for f in range(3):
            for inv in (4, 64):
                sub = [r for r in rows if r["family"] == f and r["inverse"] == inv]
                key = {**point, "family": f, "inverse": inv}
                settings.append({**key, **summarize(sub)})
                if name == "full":
                    controls.append(
                        {
                            "h": h,
                            "family": f,
                            "inverse": inv,
                            **{
                                k: fmean(r[k] for r in sub)
                                for k in (
                                    "prior",
                                    "immediate",
                                    "myopic",
                                    "serial",
                                    "hard",
                                )
                            },
                            "prior_root_fails": sum(
                                abs(r["serial"] - r["prior"]) > h / 1e4 for r in sub
                            ),
                            "reversals": sum(r["reversals"] for r in sub),
                            "strict_misses": sum(
                                not r["reference_strict"] for r in sub
                            ),
                            "return_misses": sum(
                                not r["reference_policy"] for r in sub
                            ),
                            "reference_unbounded": sum(
                                math.isinf(r["reference_value_bound"]) for r in sub
                            ),
                            "scaled": sum(r["path"] != "Prepared" for r in sub),
                        }
                    )
        for field in [
            "loss",
            "probability_error",
            "worst_gap",
            "root",
            "execution_bound",
        ]:
            r = (min if field == "root" else max)(rows, key=lambda z: z[field])
            extremes.append(
                {
                    **point,
                    "criterion": field,
                    "index": r["label"] + 256,
                    **{
                        k: r[k]
                        for k in (
                            "page",
                            "chain",
                            "family",
                            "inverse",
                            "root",
                            "loss",
                            "loss_time",
                            "loss_state",
                            "changed",
                            "worst_gap",
                            "probability_error",
                            "execution_bound",
                            "uncertain",
                        )
                    },
                }
            )
    result = {
        "quality": combined,
        "prefixes": prefixes,
        "settings": settings,
        "limits": goals,
        "cases": extremes,
        "controls": controls,
    }
    if misses:
        result["exceptions"] = misses
    if other:
        result["vector"] = other
    return result
