"""Verify the exchange and compare paired policies, clustering by exchange block."""

import csv
import hashlib
import json
import lzma
import math
import statistics as st
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The neighboring reader imports its archive-specific helpers by filename.
sys.path[:0] = [str(HERE.parent / "selection"), str(HERE.parents[4])]

from training.quality.refresh.decisions.review import TOL, copies, decisions
from training.quality.refresh.decisions.selection.collect import BATCH
from training.quality.refresh.decisions.selection.review import align, legal_values
from training.quality.refresh.periods.review import oracle, score
from training.quality.refresh.review import require

END = 1344
STEPS = tuple(range(448, END + 1, 112))
PANELS = ("a", "b")
REFERENCES = ("swap", "14", "28")
CLOCKS = ("stable", *REFERENCES)
READOUTS = ("time", "final", "average")
Z = st.NormalDist().inv_cdf(1 - 0.05 / (2 * len(BATCH) * len(REFERENCES)))
POLICY = ("mean", "start", "optimal", "regret", "concordance", "gap_mae")
MEASURES = (*POLICY, "reset_goal", "end_age", "copies", "late_huber")
DIFF = (
    "delta",
    "se",
    "block_wins",
    "block_ties",
    "block_losses",
    "wins",
    "ties",
    "losses",
    "lower",
    "upper",
    "improves",
)


def seeds(directory=HERE):
    raw = (directory / "seeds.tsv").read_bytes()
    digest = (directory / "commitment.sha256").read_text().split()[0]
    require(hashlib.sha256(raw).hexdigest() == digest, "seed commitment")
    used = set()
    result = []
    for panel, line in zip(PANELS, raw.decode().splitlines(), strict=True):
        name, *fields = line.split("\t")
        ar, am, br, bm, count = map(int, fields)
        require(name == panel and count == 64, "panel")
        bases = (ar, am, br, bm)
        for x in bases:
            require(
                x in range(10**12, 9 * 10**12, 10000) and x not in used, "seed base"
            )
            used.add(x)
        result.append((panel, bases, count))
    return result


def check_clocks(arms, partner, states):
    require(set(arms) == set(CLOCKS), "clock arms")
    for clock in CLOCKS:
        arm = arms[clock]
        unstable = arm["unstable"]
        require(
            len(unstable) == END // 7
            and all(type(x) is int and 0 <= x <= states for x in unstable),
            "probe counts",
        )
        expected = (
            partner if clock == "swap" else copies(clock, END, unstable, states, [])
        )
        require(
            all(type(t) is int for t in arm["copies"]) and arm["copies"] == expected,
            f"{clock} schedule",
        )
    # A copy follows the update and cannot affect the probe at that step.
    for a, b in combinations(arms.values(), 2):
        split = min(set(a["copies"]) ^ set(b["copies"]), default=END)
        require(
            a["unstable"][: split // 7] == b["unstable"][: split // 7], "probe prefix"
        )
        for t, left, right in zip(STEPS, a["scores"], b["scores"], strict=True):
            if t <= split:
                require(left == right, "prediction prefix")


def readouts(task, arm, legal):
    truth = align(oracle(task)[2], legal)
    order = [menu for menu in legal if menu]

    def evaluate(q):
        policy = tuple(
            menu[row.index(max(row))] for menu, row in zip(order, q, strict=True)
        )
        return {**score(task, policy), **decisions(list(zip(q, truth, strict=True)))}

    losses, points = [], []
    for expected, (step, late, flat) in zip(STEPS, arm["scores"], strict=True):
        require(type(step) is int and step == expected, "checkpoint")
        require(
            type(late) in (int, float) and math.isfinite(late) and late >= 0,
            "late loss",
        )
        require(all(type(x) in (int, float) for x in flat), "action value")
        points.append(legal_values(flat, legal))
        losses.append(late)
    curve = [evaluate(q) for q in points]
    averaged = tuple(
        tuple(map(st.fmean, zip(*rows, strict=True)))
        for rows in zip(*points, strict=True)
    )
    fields = (*POLICY, "reset_goal") if task == "cliff" else POLICY
    outcomes = {
        "time": {k: st.fmean(row[k] for row in curve) for k in fields},
        "final": curve[-1],
        "average": evaluate(averaged),
    }
    for key, metrics in outcomes.items():
        metrics.update(
            late_huber=losses[-1] if key == "final" else st.fmean(losses),
            copies=len(arm["copies"]),
            end_age=END - arm["copies"][-1],
        )
    return outcomes


def check(block, task, seeds):
    edges, live, _ = oracle(task)
    require(len(block) == 2 and len(seeds) == 4 and len(set(seeds)) == 4, "pair")
    partners = []
    for i, row in enumerate(block):
        spec = {
            "task": task,
            "batch": BATCH[task],
            "seed": seeds[2 * i],
            "engine": "schedule",
            "method": "double",
            "boundary": "fit",
            "inference": "resident",
            "hidden": 127,
            "rate": 0.004,
            "gamma": 0.95,
            "steps": END,
            "sync": 14,
        }
        require(
            row["spec"] == spec and row["model_seed"] == seeds[2 * i + 1],
            "invalid inputs",
        )
        for menu, actions in zip(row["legal"], edges, strict=True):
            require(
                all(type(x) is int for x in menu)
                and sorted(menu) == list(range(len(actions))),
                "legal actions",
            )
        arms = row["arms"]
        check_clocks(arms, block[1 - i]["arms"]["stable"]["copies"], len(live))
        partners.append({k: readouts(task, arms[k], row["legal"]) for k in CLOCKS})
    return {
        (clock, readout): tuple(p[clock][readout] for p in partners)
        for clock in CLOCKS
        for readout in READOUTS
    }


def aggregate(panel, bases, count, directory=HERE):
    with lzma.open(directory / f"{panel}.jsonl.xz") as stream:
        for i in range(1, count + 1):
            inputs = tuple(base + i for base in bases)
            for task in BATCH:
                yield task, check(json.loads(stream.readline()), task, inputs)
        require(not stream.read(1), "extra data")


def groups(directory=HERE):
    result = defaultdict(list)
    for name, bases, count in seeds(directory):
        for task, block in aggregate(name, bases, count, directory):
            for (clock, readout), partners in block.items():
                for panel in (name, "both"):
                    result[panel, task, readout, clock].append(partners)
    return result


def counts(deltas):
    wins = sum(d > TOL for d in deltas)
    losses = sum(d < -TOL for d in deltas)
    return wins, len(deltas) - wins - losses, losses


def difference(left, right):
    individual, blocks = [], []
    for a, b in zip(left, right, strict=True):
        require(len(a) == len(b) == 2, "block size")
        changes = [x["mean"] - y["mean"] for x, y in zip(a, b, strict=True)]
        blocks.append(st.fmean(changes))
        individual.extend(changes)
    require(len(blocks) >= 2, "insufficient blocks")
    return (
        st.fmean(blocks),
        st.stdev(blocks) / math.sqrt(len(blocks)),
        *counts(blocks),
        *counts(individual),
    )


def summary(records):
    for (panel, task, readout, clock), rows in sorted(records.items()):
        flat = [x for block in rows for x in block]
        metrics = [
            st.fmean(r[k] for r in flat) if k in flat[0] else "" for k in MEASURES
        ]
        cells = [panel, task, readout, clock, len(rows), len(flat), *metrics]
        for ref in REFERENCES:
            effect = difference(rows, records[panel, task, readout, ref])
            limits = [""] * 3
            if (panel, readout, clock) == ("both", "time", "stable"):
                delta, se = effect[:2]
                lo, hi = delta - Z * se, delta + Z * se
                positive = all(
                    difference(
                        records[p, task, readout, clock], records[p, task, readout, ref]
                    )[0]
                    > 0
                    for p in PANELS
                )
                limits = [lo, hi, int(positive and lo > 0)]
            cells.extend((*effect, *limits))
        yield cells


def report(records):
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    columns = [
        "panel",
        "task",
        "readout",
        "clock",
        "blocks",
        "fits",
        *MEASURES,
        *(f"vs_{ref}_{field}" for ref in REFERENCES for field in DIFF),
    ]
    out.writerow(columns)
    for row in summary(records):
        require(len(row) == len(columns), "table shape")
        out.writerow(f"{x:.10f}" if isinstance(x, float) else x for x in row)


if __name__ == "__main__":
    report(groups())
