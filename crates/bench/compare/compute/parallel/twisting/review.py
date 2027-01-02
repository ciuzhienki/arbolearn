# usage: python3 -BS review.py RECORDS NEW_OUTPUT_DIR [--replay]
"""Audit sealed phases and regenerate the development tables."""

import csv
import json
import lzma
import sys
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from math import comb, sqrt
from pathlib import Path
from statistics import fmean, variance

from development import (
    Observation,
    Run,
    check,
    correction,
    jobs,
    perform,
    stamp,
    tune,
    verify,
)
from moments import reduced, second
from particles import METHODS, Record


def validate(run, obs):
    r = obs.record
    n = run.width
    attempts = n * sum(bool(a) for a in METHODS[run.method])
    check(all(type(x) is int for x in r), "integer masses")
    check(
        0 <= r.failed_mass <= r.total_mass and r.denominator > 0 and r.total_mass > 0,
        "weights",
    )
    check(
        r.total_mass**2 <= n * r.mass_squares and r.mass_squares <= r.total_mass**2,
        "ess",
    )
    check(
        0 <= r.failures <= n and (r.failed_mass == 0) == (r.failures == 0),
        "failure mass",
    )
    check((r.failed_mass == r.total_mass) == (r.failures == n), "full failure mass")
    check(
        1 <= r.ancestors <= r.second <= r.first <= n
        and 0 <= r.lost_alerts <= attempts // n,
        "ancestry",
    )
    check(r.trials >= attempts and r.bits >= 0, "work")
    if max(METHODS[run.method]) <= 1:
        check(r.total_mass == r.denominator, "mass conservation")
    if min(METHODS[run.method]) < 0:
        check(not r.lost_alerts, "quota coverage")
    check(obs.accept is (64 * r.failed_mass < r.denominator), "absolute decision")
    check(
        obs.normalized_accept is (64 * r.failed_mass < r.total_mass), "ratio decision"
    )
    check(type(obs.cpu_ns) is int and obs.cpu_ns >= 0, "clock")


def read(root, stage, winner, replay):
    table = {}
    with lzma.open(root / (stage + ".jsonl.xz"), "rt", encoding="ascii") as inp:
        for run, line in zip(jobs(stage, winner), inp, strict=True):
            key, row, *rest = json.loads(line)
            check(Run(*key) == run and run not in table, "sequence")
            obs = Observation(Record(*row), *rest)
            validate(run, obs)
            if replay:
                check(perform(stage, run)[:-1] == obs[:-1], "replay")
            table[run] = obs
    return table


def stages(root, replay):
    clocks = json.loads((root / "clock.json").read_bytes())
    winner = None
    info = {}
    for stage, rule in (("tune", tune), ("develop", correction), ("correct", None)):
        if stage == "correct" and not info["enabled"]:
            check(
                not (root / "correct.json").exists()
                and not (root / "correct.jsonl.xz").exists(),
                "unexpected correction",
            )
            break
        rows = read(root, stage, winner, replay)
        info = rule(rows) if rule else {}
        claimed = json.loads((root / (stage + ".json")).read_bytes())
        check(stamp(root, stage, info) == claimed, "phase commitment")
        clock = clocks.pop(stage)
        check(clock["plans"] == len(rows), "plan count")
        check(clock["plans_ns"] == sum(x.cpu_ns for x in rows.values()), "plan time")
        check(
            clock["process_ns"] >= clock["plans_ns"] and clock["wall_ns"] >= 0,
            "batch time",
        )
        if stage == "tune":
            winner = info["winner"]
        yield stage, rows
    check(not clocks, "unexpected phase")


def metrics(y, p):
    r = y.record
    risk = r.failed_mass / r.denominator
    ratio = r.failed_mass / r.total_mass
    value = 1 - 64 * p
    miss = r.failures == 0
    return {
        "raw": Q(r.failed_mass, r.denominator),
        "bias": risk - p,
        "mse": (risk - p) ** 2,
        "over_one": risk > 1,
        "mass": r.total_mass / r.denominator,
        "ess": r.total_mass**2 / r.mass_squares,
        "first": r.first,
        "second": r.second,
        "origins": r.ancestors,
        "lost_alerts": r.lost_alerts,
        "miss": miss,
        "accept": y.accept,
        "value": value * y.accept,
        "regret": max(value, 0) - value * y.accept,
        "severe": p * y.accept,
        "unseen": p * (y.accept and miss),
        "ratio_bias": ratio - p,
        "ratio_mse": (ratio - p) ** 2,
        "ratio_accept": y.normalized_accept,
        "ratio_value": value * y.normalized_accept,
        "ratio_severe": p * y.normalized_accept,
        "changed": y.accept != y.normalized_accept,
    }


@cache
def theoretical(n, s, a, name):
    schedule = METHODS[name]
    if min(schedule) < 0:
        return "-"
    events = tuple(8 * i for i, g in enumerate(schedule, 1) if g)
    args = n, Q(s, 256), Q(a, 256), max(1, *schedule), events, 32
    result = second(*args)
    check(reduced(*args) == (result.variance, result.covariance), "independent moments")
    return float(result.variance)


def summarize(rows):
    cells = defaultdict(list)
    for run, obs in rows.items():
        key = (run.width, run.retention, run.accuracy, run.method)
        bucket = cells[key]
        check(run.repetition == len(bucket), "pair index")
        p = float(Q(run.retention, 256) ** 32)
        bucket.append(metrics(obs, p))
    return cells


@cache
def direct_accept(n, s):
    p = Q(s, 256) ** 32
    return float(
        sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range((n - 1) // 64 + 1))
    )


def groups(cells):
    for (n, s, a, name), bucket in sorted(cells.items()):
        direct = cells[n, s, a, "Direct"]
        baseline = variance(x["raw"] for x in direct)
        floor = Q(1, len(bucket) * n * n)
        relative = variance(x["raw"] for x in bucket) / max(floor, baseline)
        exact = theoretical(n, s, a, name)
        reference = theoretical(n, s, a, "Direct")
        decisions = [v["bias"] for v in bucket if v["accept"]]
        normalized = [v["ratio_bias"] for v in bucket if v["ratio_accept"]]
        yield {
            "width": n,
            "s256": s,
            "a256": a,
            "method": name,
            "repeats": len(bucket),
            "truth": float(Q(s, 256) ** 32),
            "exact_mse": exact,
            "floored_score": float(relative),
            "relative_variance": float(relative) if baseline else "-",
            "zero_direct_variance": int(not baseline),
            "exact_ratio": exact / reference if exact != "-" and reference else "-",
            "direct_equivalent": n * reference / exact
            if exact not in ("-", 0)
            else "-",
            "exact_direct_accept": direct_accept(n, s),
            **{key: fmean(v[key] for v in bucket) for key in bucket[0]},
            "accepted_bias": fmean(decisions) if decisions else "-",
            "ratio_accepted_bias": fmean(normalized) if normalized else "-",
        }


def comparison(role, control, accuracy):
    if role == "tuned":
        return "tuned"
    if control == "Shrink":
        return "exploratory"
    return "primary" if control == "Direct" and accuracy == 240 else "secondary"


def contrasts(cells, role, candidate, against):
    strata = defaultdict(list)
    for (n, s, a, name), bucket in sorted(cells.items()):
        if name not in against:
            continue
        guided = cells[n, s, a, candidate]
        row = {"s": s}
        for k in ("mse", "value", "severe", "bias", "accept"):
            diffs = [g[k] - b[k] for g, b in zip(guided, bucket, strict=True)]
            row[k] = fmean(diffs), variance(diffs) / len(diffs)
        ratio = []
        for m, values in ((candidate, guided), (name, bucket)):
            predicted = theoretical(n, s, a, m)
            ratio.append((fmean(y["mse"] for y in values), predicted))
        strata[n, a, name].append((row, ratio))
    for (n, a, name), comparisons in sorted(strata.items()):
        count = len(comparisons)
        out = {
            "role": comparison(role, name, a),
            "candidate": candidate,
            "width": n,
            "a256": a,
            "control": name,
        }
        for k in ("mse", "value", "severe", "bias", "accept"):
            out[k + "_delta"] = fmean(cell[k][0] for cell, _ in comparisons)
            out[k + "_se"] = sqrt(sum(cell[k][1] for cell, _ in comparisons)) / count
        for i, label in enumerate(("mse_ratio", "exact_ratio")):
            numerators = [pair[0][i] for _, pair in comparisons]
            denominators = [pair[1][i] for _, pair in comparisons]
            for cell, pair in comparisons:
                x, y = pair[0][i], pair[1][i]
                out[f"{label}_s{cell['s']}"] = (
                    x / y if x != "-" and y not in ("-", 0) else "-"
                )
            out[label + "_equal_cells"] = (
                "-"
                if "-" in numerators or "-" in denominators or not all(denominators)
                else fmean(x / y for x, y in zip(numerators, denominators, strict=True))
            )
            out[label] = (
                "-"
                if "-" in numerators or "-" in denominators or not sum(denominators)
                else sum(numerators) / sum(denominators)
            )
        yield out


def costs(stage, rows):
    buckets = defaultdict(list)
    for run, obs in rows.items():
        buckets[run.width, run.method].append(obs)
    for (n, name), data in sorted(buckets.items()):
        total = n * len(data)
        updates = total * sum(k != 0 for k in METHODS[name])
        yield {
            "stage": stage,
            "width": n,
            "method": name,
            "plans": len(data),
            "transitions": 32 * total,
            "sensor_draws": 3 * total,
            "simulator_bits": 35 * 8 * total,
            "guide_terms": total * sum(k > 1 for k in METHODS[name]),
            "quota_tests": 2 * total * sum(k < 0 for k in METHODS[name]),
            "cdf_terms": updates,
            "parent_draws": updates,
            "copies": updates,
            "rejected": sum(o.record.trials for o in data) - updates,
            "proposal_bits": sum(o.record.bits for o in data),
            "weight_updates": updates,
            "terminal_terms": total,
            "cpu_ns": sum(o.cpu_ns for o in data),
            "zero_cpu": sum(o.cpu_ns == 0 for o in data),
        }


def stage_costs(root):
    timings = json.loads((root / "clock.json").read_bytes())
    for stage in ("tune", "develop", "correct"):
        if stage not in timings:
            continue
        item = timings[stage]
        yield {
            "stage": stage,
            "plans": item["plans"],
            "plans_ns": item["plans_ns"],
            "collection_ns": item["process_ns"] - item["plans_ns"],
            "selection_ns": item.get("selection_ns", 0),
            "process_ns": item["process_ns"],
            "wall_ns": item["wall_ns"],
        }


def save(dest, name, rows):
    with (dest / name).open("x", encoding="ascii", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        for i, row in enumerate(rows):
            if i == 0:
                writer.writerow(row)
            writer.writerow(
                f"{v:.10g}" if isinstance(v, float) else v for v in row.values()
            )


def main(args):
    if len(args) not in (2, 3) or (len(args) == 3 and args[2] != "--replay"):
        raise SystemExit(
            "usage: python3 -BS review.py RECORDS NEW_OUTPUT_DIR [--replay]"
        )
    verify(full=True)
    root, dest = map(Path, args[:2])
    check(not dest.exists(), "new output directory required")
    dev = {}
    bill = []
    for stage, rows in stages(root, len(args) == 3):
        bill.extend(costs(stage, rows))
        if stage == "tune":
            calibration = rows
        else:
            dev.update(rows)
    dest.mkdir()
    cells = summarize(dev)
    save(dest, "stages.tsv", stage_costs(root))
    save(dest, "costs.tsv", bill)
    save(dest, "tuning.tsv", groups(summarize(calibration)))
    save(dest, "summary.tsv", groups(cells))
    selected = tune(calibration)
    controls = {k[3] for k in cells} - {"Guided"}
    primary = contrasts(cells, "primary", "Guided", controls)
    tuned = contrasts(
        cells, "tuned", selected["schedule"], ("Direct", selected["winner"])
    )
    save(dest, "paired.tsv", [*primary, *tuned])


if __name__ == "__main__":
    main(sys.argv[1:])
