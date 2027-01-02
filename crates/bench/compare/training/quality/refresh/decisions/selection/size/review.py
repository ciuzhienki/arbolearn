"""Compare fixed checkpoints, averaged weights, and means of legal action values."""

import csv
import hashlib
import json
import lzma
import statistics as st
import sys
from collections import defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[5]), str(HERE.parent), str(HERE.parent / "single")]

from gather import LOSSES, STEPS, TASKS, verify
from training.quality.refresh.decisions.review import decisions
from training.quality.refresh.decisions.selection.review import (
    DIFF,
    Z,
    align,
    difference,
    legal_values,
)
from training.quality.refresh.decisions.selection.single.review import policy
from training.quality.refresh.periods.review import oracle, score
from training.quality.refresh.review import require

STRIDE = 128
POINTS = STEPS[STRIDE]
WINDOWS = {
    "two": POINTS[::8],
    "three": POINTS[::4],
    "five": POINTS[::2],
    "nine": POINTS,
    "late_three": POINTS[-3:],
}
METRICS = ("mean", "start", "reset_goal", "optimal", "regret", "concordance", "gap_mae")
REFERENCES = ("fixed", "three", "final")
PRIMARY = {("weights", "fixed"), ("nine", "fixed"), ("nine", "three")}


def fixed_steps(rows):
    """Choose once from the published means. Exact ties favor the later step."""
    scores = defaultdict(dict)
    for row in rows:
        label = row["readout"]
        if row["panel"] != "both" or row["period"] != "28" or not label.isdecimal():
            continue
        key = row["task"], row["loss"]
        step, mean = int(label), Decimal(row["mean"])
        require(step not in scores[key] and mean.is_finite(), "historical mean")
        scores[key][step] = mean
    require(set(scores) == set(product(TASKS, LOSSES)), "historical tasks")
    result = {}
    for key, values in scores.items():
        require(sorted(values) == list(POINTS), "historical checkpoints")
        result[key] = max(POINTS, key=lambda t: (values[t], t))
    return result


def panels():
    raw = (HERE / "seeds.tsv").read_bytes()
    digest = (HERE / "commitment.sha256").read_text().split()[0]
    require(hashlib.sha256(raw).hexdigest() == digest, "seed commitment")
    seen = set()
    result = []
    for expected, line in zip("ab", raw.decode().splitlines(), strict=True):
        name, *numbers = line.split("\t")
        replay, initial, n = map(int, numbers)
        require(name == expected and n == 128, "panel size")
        for base in (replay, initial):
            require(
                base in range(10**13, 9 * 10**13, 10000) and base not in seen,
                "seed base",
            )
            seen.add(base)
        result.append((name, replay, initial, n))
    return result


def readouts(trajectory, weights, fixed):
    readers = {
        "final": trajectory[POINTS[-1]],
        "fixed": trajectory[fixed],
        "weights": weights,
    }
    for name, times in WINDOWS.items():
        sources = [trajectory[t] for t in times]
        readers[name] = tuple(
            tuple(map(st.fmean, zip(*rows, strict=True)))
            for rows in zip(*sources, strict=True)
        )
    return readers


def check(row, task, replay, initial, fixed):
    verify(row, task, replay, initial)
    order = row["legal"]
    menus = [m for m in order if m]
    chosen = {}
    for loss, snapshots, compressed in row["trials"]:
        trajectory = {t: legal_values(flat, order) for t, flat in snapshots}
        weights = next(flat for d, flat, *_ in compressed if d == STRIDE)
        readers = readouts(trajectory, legal_values(weights, order), fixed[task, loss])
        for key, q in readers.items():
            chosen[loss, key] = policy(menus, q), q

    # Use the task model only after each policy has been chosen.
    q_star = oracle(task)[2]
    for menu, actions in zip(order, q_star, strict=True):
        require(
            all(type(x) is int for x in menu)
            and sorted(menu) == list(range(len(actions))),
            "legal actions",
        )
    truth = align(q_star, order)
    result = {}
    for (loss, key), (actions, q) in chosen.items():
        reference = chosen[loss, "nine"][0]
        result[loss, key] = {
            **score(task, actions),
            **decisions(list(zip(q, truth, strict=True))),
            "changes": sum(a != b for a, b in zip(actions, reference, strict=True)),
            "decisions": len(actions),
        }
    return result


def collect(fixed):
    groups = defaultdict(list)
    for panel, replay, initial, n in panels():
        with lzma.open(HERE / f"{panel}.jsonl.xz") as src:
            for i in range(1, n + 1):
                for task in TASKS:
                    block = check(
                        json.loads(src.readline()), task, replay + i, initial + i, fixed
                    )
                    for key, row in block.items():
                        for p in (panel, "both"):
                            groups[p, task, *key].append(row)
            require(not src.read(1), "extra data")
    return groups


def report(groups, fixed):
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    columns = [
        "panel",
        "task",
        "loss",
        "period",
        "stride",
        "readout",
        "forwards",
        "fixed_step",
        "n",
        *METRICS,
        "changes",
        "decisions",
        "disagreement",
        *(f"vs_{ref}_{k}" for ref in REFERENCES for k in DIFF),
        *(
            f"vs_{ref}_{k}"
            for ref in ("fixed", "three")
            for k in ("primary", "lower", "upper", "improves")
        ),
    ]
    out.writerow(columns)
    for (panel, task, loss, key), rows in sorted(groups.items()):
        means = [st.fmean(r[k] for r in rows) if k in rows[0] else "" for k in METRICS]
        changes = sum(r["changes"] for r in rows)
        total = sum(r["decisions"] for r in rows)
        effects = {
            ref: difference(rows, groups[panel, task, loss, ref]) for ref in REFERENCES
        }
        cells = [
            panel,
            task,
            loss,
            28,
            STRIDE,
            key,
            len(WINDOWS[key]) if key in WINDOWS else 1,
            fixed[task, loss],
            len(rows),
            *means,
            changes,
            total,
            changes / total,
            *(v for values in effects.values() for v in values),
        ]
        for ref in ("fixed", "three"):
            if panel != "both" or loss != "huber" or (key, ref) not in PRIMARY:
                cells.extend([0, "", "", ""])
                continue
            delta, se = effects[ref][:2]
            lo, hi = delta - Z * se, delta + Z * se
            positive = all(
                difference(groups[p, task, loss, key], groups[p, task, loss, ref])[0]
                > 0
                for p in ("a", "b")
            )
            cells.extend([1, lo, hi, int(positive and lo > 0)])
        require(len(cells) == len(columns), "table shape")
        out.writerow(f"{v:.10f}" if isinstance(v, float) else v for v in cells)


if __name__ == "__main__":
    with (HERE.parent / "summary.tsv").open(newline="") as stream:
        fixed = fixed_steps(csv.DictReader(stream, delimiter="\t"))
    report(collect(fixed), fixed)
