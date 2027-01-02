"""Reconstruct schedule charges and both accuracy decisions from stored outputs."""

import csv
import math
from functools import cache

import design as d

IDENTITY = "label family horizon inverse"
BASELINE = (
    "prior immediate myopic serial hard reversals serial_ties path serial_error "
    "reference_value_bound reference_return_bound reference_strict reference_policy"
)
WORK = (
    "pairs slope_rows derivatives products tangents corrections shifts prior_rows "
    "prior_compositions compositions applications offset_compositions "
    "offset_applications offset_additions"
)
ERRORS = (
    "value_error gap_error probability_error changed ties worst_gap gain loss "
    "loss_time loss_state near remaining root regret greedy_delta mode_delta "
    "readout plain weighted signed value_bound execution_bound gap_bound "
    "probability_ok uncertain strict policy"
)
COUNTS = frozenset(
    [
        "changed",
        "ties",
        "loss_time",
        "loss_state",
        "near",
        "probability_ok",
        "uncertain",
        "strict",
        "policy",
        "reversals",
        "serial_ties",
        "reference_strict",
        "reference_policy",
    ]
)
SIGNED = frozenset(
    [
        "prior",
        "immediate",
        "myopic",
        "serial",
        "hard",
        "root",
        "greedy_delta",
        "mode_delta",
    ]
)
ACCURACY = 1e-8
INPUTS = tuple(
    (IDENTITY + " rule start stride rounds passes depth " + WORK + " " + ERRORS).split()
)


@cache
def work(h, plan):
    blocks = h // plan.stride
    k = plan.rounds
    s = 0 if plan.rule == "Jacobi" else k
    p = int(plan.start == "Prior")
    up = blocks - 2
    down = blocks - 1
    return {
        "pairs": h * (k + 1),
        "slope_rows": 2 * h * s,
        "derivatives": 2 * h * k * (plan.rule == "Newton"),
        "products": (h - blocks) * s,
        "tangents": blocks * s,
        "corrections": down * s,
        "shifts": down * (k - s),
        "prior_rows": 2 * h * p,
        "prior_compositions": p * (h - blocks),
        "compositions": (s + p) * up,
        "applications": (s + p) * down,
        "offset_compositions": up,
        "offset_applications": down,
        "offset_additions": 2 * h,
    }


def number(row, key):
    raw = row[key]
    if key == "path":
        d.require(raw in ("Prepared", "Scaled", "RepeatedScaled"), key)
        return raw
    x = int(raw) if key in COUNTS else float(raw)
    d.require(math.isfinite(x), key)
    if key not in SIGNED:
        d.require(x >= (-ACCURACY if key == "regret" else 0), key)
    return x


def cutoff(units):
    return math.nextafter(units / 10000, 0.0)


def references(panel, path):
    with (path / "models.tsv").open() as source:
        reader = csv.DictReader(source, delimiter="\t")
        d.require(reader.fieldnames == (IDENTITY + " " + BASELINE).split(), "models")
        for key in d.cases(panel):
            r = next(reader, None)
            d.require(r and None not in r and d.case(r) == key, key)
            v = {k: number(r, k) for k in BASELINE.split()}
            h = key[2]
            d.require(
                v["reversals"] <= 2 * h
                and v["serial_ties"] <= 2 * h
                and v["serial_error"] <= ACCURACY
                and v["reference_strict"] in (0, 1)
                and v["reference_policy"] == (v["reference_return_bound"] <= cutoff(h))
                and (
                    not v["reference_strict"]
                    or max(v["reference_value_bound"], v["reference_return_bound"])
                    <= cutoff(1)
                )
                and max(v[k] for k in ("prior", "immediate", "myopic", "serial"))
                <= v["hard"] + ACCURACY,
                key,
            )
            yield key, v
        d.require(next(reader, None) is None, "unexpected extra references")


def failures(v, h, target):
    """Return nonexclusive failures. A proof may miss for a good policy."""
    error = max(v["gain"], v["loss"])
    if target == "policy":
        return {
            "executed": error > h / 10000,
            "proof_execution": v["execution_bound"] > cutoff(h),
        }
    d.require(target == "strict", target)
    return {
        "executed": error > 1e-4,
        "predicted": v["value_error"] > 1e-4,
        "probability": v["probability_error"] > 1e-5,
        "greedy": v["changed"] != 0,
        "proof_execution": v["execution_bound"] > cutoff(1),
        "proof_value": v["value_bound"] > cutoff(1),
        "proof_probability": not v["probability_ok"],
        "proof_sign": v["uncertain"] != 0,
    }


def audit(key, p, row, model):
    h = key[2]
    d.require(tuple(row) == INPUTS, "plans")
    charges = work(h, p)
    d.require(all(int(row[k]) == n for k, n in charges.items()), (key, p, "counts"))
    v = {k: number(row, k) for k in ERRORS.split()}
    err = max(v["gain"], v["loss"])
    tol = ACCURACY
    d.require(
        v["near"] <= v["changed"] <= 2 * h
        and v["ties"] <= 2 * h
        and v["uncertain"] <= 2 * h
        and v["loss_time"] < h
        and v["loss_state"] < 2
        and v["remaining"] <= err + tol
        and v["remaining"] * h + tol >= err
        and v["worst_gap"] <= v["gap_error"] + tol
        and (v["changed"] or v["worst_gap"] == 0)
        and v["probability_ok"] in (0, 1)
        and v["probability_error"] <= 1,
        (key, p, "diagnostics"),
    )
    d.require(
        abs(model["hard"] - model["serial"] - v["root"] - v["regret"]) <= tol
        and -v["loss"] - tol <= v["root"] <= v["gain"] + tol
        and max(v["greedy_delta"], v["mode_delta"])
        <= model["hard"] - model["serial"] + tol,
        (key, p, "payoffs"),
    )
    d.require(
        err <= min(v["signed"], v["execution_bound"]) + tol
        and v["value_error"] <= min(v["readout"], v["value_bound"]) + tol
        and v["gap_error"] <= v["gap_bound"] + tol
        and (not v["probability_ok"] or v["probability_error"] <= 1e-5 + 1e-10)
        and v["signed"] <= v["weighted"] + tol
        and v["weighted"] <= v["plain"] + tol
        and v["plain"] <= v["readout"] + tol,
        (key, p, "bounds"),
    )
    for target in d.TARGETS:
        passed = not any(failures(v, h, target).values())
        d.require(v[target] == passed, (key, p, target))
    return v
