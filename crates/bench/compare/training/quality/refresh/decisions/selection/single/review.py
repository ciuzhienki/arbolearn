"""Score compressed policies against the final model and the full teacher."""

import csv
import hashlib
import json
import lzma
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[5]), str(HERE.parent)]

from gather import STEPS, TASKS, verify
from training.quality.refresh.decisions.review import decisions
from training.quality.refresh.decisions.selection.review import (
    Z,
    align,
    difference,
    legal_values,
)
from training.quality.refresh.periods.review import oracle, score
from training.quality.refresh.review import require

METRICS = (
    "mean",
    "start",
    "reset_goal",
    "optimal",
    "regret",
    "concordance",
    "gap_mae",
    "rmse",
    "withheld_rate",
)
COUNTS = ("rows", "changes", "withheld", "withheld_changes", "identical")
PRIMARY = ("teacher", "weights", "head")


def panels():
    raw = (HERE / "seeds.tsv").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == (HERE / "commitment.sha256").read_text().split()[0],
        "seed commitment",
    )
    seen = set()
    for key, line in zip("ab", raw.decode().splitlines(), strict=True):
        name, first, second, n = line.split("\t")
        require(key == name and int(n) == 128, "panel size")
        for seed in (int(first), int(second)):
            require(
                seed in range(10**11, 9 * 10**11, 10000) and seed not in seen,
                "seed collision",
            )
            seen.add(seed)
        yield name, int(first), int(second), int(n)


def policy(menus, q):
    return tuple(menu[row.index(max(row))] for menu, row in zip(menus, q, strict=True))


def deviation(q, teacher, actions, reference, fold):
    errors = [
        x - y
        for p, t in zip(q, teacher, strict=True)
        for x, y in zip(p, t, strict=True)
    ]
    changed = [a != b for a, b in zip(actions, reference, strict=True)]
    masked = changed[fold::3]
    return {
        "rmse": math.sqrt(st.fmean(d * d for d in errors)),
        "maximum": max(map(abs, errors)),
        "rows": len(changed),
        "changes": sum(changed),
        "withheld": len(masked),
        "withheld_changes": sum(masked),
        "withheld_rate": st.fmean(masked),
        "identical": int(not any(changed)),
    }


def check(row, task, replay, initial):
    verify(row, task, replay, initial)
    order = row["legal"]
    menus = [m for m in order if m]
    result = {}
    for loss, snapshots, compressed in row["trials"]:
        trajectory = {t: legal_values(flat, order) for t, flat in snapshots}
        for stride, *outputs in compressed:
            sources = [trajectory[t] for t in STEPS[stride]]
            teacher = tuple(
                tuple(map(st.fmean, zip(*rows, strict=True)))
                for rows in zip(*sources, strict=True)
            )
            reference = policy(menus, teacher)
            readers = {"final": trajectory[1536], "teacher": teacher}
            for name, flat in zip(("weights", "head", "partial"), outputs, strict=True):
                readers[name] = legal_values(flat, order)
            for name, q in readers.items():
                actions = policy(menus, q)
                result[loss, stride, name] = (
                    actions,
                    q,
                    deviation(q, teacher, actions, reference, replay % 3),
                )
    # Use the exact model only after all choices are fixed.
    q_star = oracle(task)[2]
    for menu, truth in zip(order, q_star, strict=True):
        require(sorted(menu) == list(range(len(truth))), "illegal menu")
    truth = align(q_star, order)
    return {
        key: {
            **stats,
            **decisions(list(zip(q, truth, strict=True))),
            **score(task, actions),
        }
        for key, (actions, q, stats) in result.items()
    }


def collect():
    groups = defaultdict(list)
    for panel, first, second, n in panels():
        with lzma.open(HERE / f"{panel}.jsonl.xz") as src:
            for i in range(1, n + 1):
                for task in TASKS:
                    records = check(
                        json.loads(src.readline()), task, first + i, second + i
                    )
                    for key, result in records.items():
                        for p in (panel, "both"):
                            groups[p, task, *key].append(result)
            require(not src.read(1), "extra data")
    return groups


def report(groups):
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    peers = ("final", "teacher")
    terms = ("delta", "se", "wins", "ties", "losses")
    out.writerow(
        [
            "panel",
            "task",
            "loss",
            "stride",
            "readout",
            "n",
            *METRICS,
            *COUNTS,
            "maximum",
            *(f"vs_{ref}_{name}" for ref in peers for name in terms),
            "lower",
            "upper",
            "improves",
        ]
    )
    for (panel, task, loss, stride, readout), rows in sorted(groups.items()):
        means = [
            st.fmean(r[k] for r in rows) if rows[0].get(k) is not None else ""
            for k in METRICS
        ]
        counts = [sum(r[k] for r in rows) for k in COUNTS]
        effects = [
            difference(rows, groups[panel, task, loss, stride, ref]) for ref in peers
        ]
        limits = [""] * 3
        if panel == "both" and loss == "huber" and stride == 128 and readout in PRIMARY:
            delta, se = effects[0][:2]
            lo, hi = delta - Z * se, delta + Z * se
            positive = all(
                difference(
                    groups[p, task, loss, stride, readout],
                    groups[p, task, loss, stride, "final"],
                )[0]
                > 0
                for p in ("a", "b")
            )
            limits = [lo, hi, int(lo > 0 and positive)]
        entries = [
            panel,
            task,
            loss,
            stride,
            readout,
            len(rows),
            *means,
            *counts,
            max(r["maximum"] for r in rows),
            *(x for xs in effects for x in xs),
            *limits,
        ]
        out.writerow(f"{v:.10f}" if isinstance(v, float) else v for v in entries)


if __name__ == "__main__":
    report(collect())
