"""Rebuild frozen checkpoint selection and all paired test statistics."""

import csv
import hashlib
import json
import lzma
import math
import statistics as st
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from collect import ARMS, BATCH, STEPS, cases
from training.quality.refresh.decisions.review import TOL, decisions
from training.quality.refresh.periods.review import oracle, score
from validation import HERE, compare, labels, require, select

PRIMARY = {
    ("ranking", 28, "time"): "huber",
    ("huber", 28, "regret"): "validation",
    ("huber", 28, "average"): "final",
}
Z = st.NormalDist().inv_cdf(1 - 0.05 / 18)
METRICS = (
    "mean",
    "start",
    "reset_goal",
    "optimal",
    "regret",
    "concordance",
    "gap_mae",
    "step",
    "late",
    "validation",
    "empirical_regret",
    "empirical_agreement",
)
REFERENCES = ("final", "training", "validation", "huber")
DIFF = ("delta", "se", "wins", "ties", "losses")


def seeds():
    raw = (HERE / "seeds.tsv").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == (HERE / "commitment.sha256").read_text().split()[0],
        "seed commitment",
    )
    used = set()
    for name, line in zip(("a", "b"), raw.decode().splitlines(), strict=True):
        label, *entries = line.split("\t")
        first, second, validation, n = map(int, entries)
        require(name == label and n == 128, "panel size")
        for base in (first, second, validation):
            require(
                base not in used and base in range(10**10, 9 * 10**10, 10000),
                "invalid seed base",
            )
            used.add(base)
        yield name, first, second, validation, n


def legal_values(flat, order):
    require(all(math.isfinite(x) for x in flat), "nonfinite scores")
    fmt = f"<{len(flat)}f"
    require(
        struct.unpack(fmt, struct.pack(fmt, *flat)) == tuple(flat),
        "prediction precision",
    )
    result = []
    offset = 0
    for menu in order:
        if menu:
            end = offset + len(menu)
            result.append(tuple(flat[offset:end]))
            offset = end
    require(offset == len(flat), "length")
    return tuple(result)


def align(values, order):
    return tuple(
        tuple(row[a] for a in menu)
        for row, menu in zip(values, order, strict=True)
        if menu
    )


def evaluate(task, point, order, truth):
    policy = tuple(
        menu[row.index(max(row))] for menu, row in zip(order, point.q, strict=True)
    )
    outcome = score(task, policy)
    return {
        **outcome,
        **decisions(list(zip(point.q, truth, strict=True))),
        "step": point.step,
        "late": point.late,
        "validation": point.validation,
        "empirical_regret": point.regret,
        "empirical_agreement": point.agreement,
    }


def check(data, task, replay, initial, validation):
    spec = {
        "task": task,
        "batch": BATCH[task],
        "seed": replay,
        "engine": "schedule",
        "method": "double",
        "boundary": "fit",
        "inference": "resident",
        "hidden": 127,
        "rate": 0.004,
        "gamma": 0.95,
        "steps": 1536,
        "sync": 14,
    }
    require(data["spec"] == spec and data["model_seed"] == initial, "invalid inputs")
    order = data["legal"]
    empirical = labels(task, validation)
    for menu, row in zip(order, empirical, strict=True):
        require(sorted(menu) == list(range(len(row))), "legal actions")
    target = align(empirical, order)
    frozen = {}
    for expected, (loss, period, arm) in zip(ARMS, data["arms"], strict=True):
        require(expected == (loss, period), "mismatched treatment")
        points = []
        for step, (t, late, row) in zip(STEPS, arm, strict=True):
            require(t == step and len(row) == spec["batch"], "missing prediction")
            points.append(compare(step, late, legal_values(row, order), target))
        chosen = select(points, target)
        frozen[expected] = points, chosen

    # All readouts are fixed before loading the evaluation model.
    truth = align(oracle(task)[2], order)
    live = [m for m in order if m]
    result = {}
    for (loss, clock), (points, selected) in frozen.items():
        curve = {p.step: evaluate(task, p, live, truth) for p in points}
        for step, row in curve.items():
            result[loss, clock, str(step)] = row
        for name, p in selected.items():
            result[loss, clock, name] = (
                curve[p.step] if p.step else evaluate(task, p, live, truth)
            )
        result[loss, clock, "time"] = {
            k: st.fmean(r[k] for r in curve.values())
            for k in METRICS
            if points and k in curve[points[0].step]
        }
    return result


def aggregate(panel, first, second, validation, count):
    with lzma.open(HERE / f"{panel}.jsonl.xz") as stream:
        for i, (replay, initial) in enumerate(cases(first, second, count), 1):
            for task in BATCH:
                yield (
                    task,
                    check(
                        json.loads(stream.readline()),
                        task,
                        replay,
                        initial,
                        validation + i,
                    ),
                )
        require(not stream.read(1), "extra data")


def difference(left, right):
    ds = [x["mean"] - y["mean"] for x, y in zip(left, right, strict=True)]
    wins = sum(d > TOL for d in ds)
    losses = sum(d < -TOL for d in ds)
    return (
        st.fmean(ds),
        st.stdev(ds) / math.sqrt(len(ds)),
        wins,
        len(ds) - wins - losses,
        losses,
    )


def report(groups):
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(
        [
            "panel",
            "task",
            "loss",
            "period",
            "readout",
            "n",
            *METRICS,
            *(f"vs_{name}_{field}" for name in REFERENCES for field in DIFF),
            "primary",
            "lower",
            "upper",
            "improves",
        ]
    )
    for (panel, task, loss, period, readout), rows in sorted(groups.items()):
        means = [
            st.fmean(r[k] for r in rows) if rows[0].get(k) is not None else ""
            for k in METRICS
        ]
        effects = {}
        for name in REFERENCES:
            peer = (
                ("huber", period, readout) if name == "huber" else (loss, period, name)
            )
            effects[name] = difference(rows, groups[panel, task, *peer])
        primary = PRIMARY.get((loss, period, readout))
        limits = [""] * 4
        if primary and panel == "both":
            delta, se = effects[primary][:2]
            lo, hi = delta - Z * se, delta + Z * se
            positive = all(
                difference(
                    groups[p, task, loss, period, readout],
                    groups[
                        p,
                        task,
                        *(
                            ("huber", period, readout)
                            if primary == "huber"
                            else (loss, period, primary)
                        ),
                    ],
                )[0]
                > 0
                for p in ("a", "b")
            )
            limits = [primary, lo, hi, int(lo > 0 and positive)]
        cells = [
            panel,
            task,
            loss,
            period,
            readout,
            len(rows),
            *means,
            *(x for group in effects.values() for x in group),
            *limits,
        ]
        out.writerow(f"{x:.10f}" if isinstance(x, float) else x for x in cells)


if __name__ == "__main__":
    groups = defaultdict(list)
    for panel in seeds():
        for task, results in aggregate(*panel):
            for key, stats in results.items():
                for group in (panel[0], "both"):
                    groups[group, task, *key].append(stats)
    report(groups)
