"""Check the depth gate and compare it with random freezing within each fit."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from depth import EPS, TASKS, Decision, mean_se, side

ARMS = ("prefix", "full", "freeze", "gate")
REASONS = ("forced", "missing", "shallow", "overlap", "separate")
HEADER = (
    "gate_panel,task,stream,offset,width,reason,lower,rival,arm,visits,rows,depth,action,regret"
)
INDEX = Path(__file__).with_name("gate-cases.csv")


def records(filename):
    with filename.open(encoding="utf-8") as log:
        header = False
        for line in log:
            if HEADER in line:
                assert not header
                header = True
            elif line.startswith("gate_panel,"):
                assert header
                yield line.rstrip().split(",")


def decisions(rows, key, cases):
    task, stream, offset = key
    slots = 8 if task == "Contracts" else 4
    arms, regrets = [], {}
    evidence = set()
    for name in ARMS:
        _, t, s, i, w, reason, low, high, arm, v, n, d, a, r = next(rows)
        assert (t, int(s), int(i), arm) == (*key, name)
        width = int(w)
        assert 1 <= width <= slots and reason in REASONS
        evidence.add((width, reason, low, high))
        row = Decision(int(v), int(n), int(d), int(a), float(r))
        assert row.visits == (8 if arm == "prefix" else 128) * (width > 1)
        assert 0 <= row.depth <= row.rows <= row.visits
        assert (row.depth > 0) == (width > 1)
        assert 0 <= row.action < slots and math.isfinite(row.regret) and row.regret >= 0
        assert regrets.setdefault(row.action, row.regret) == row.regret
        arms.append(row)
    assert len(evidence) == 1, key
    width, reason, low, high = evidence.pop()
    assert (reason == "forced") == (width == 1)
    if reason in ("overlap", "separate"):
        lower, rival = float(low), float(high)
        assert math.isfinite(lower) and math.isfinite(rival)
        separated = math.nextafter(lower, -math.inf) > math.nextafter(rival, math.inf)
        assert separated == (reason == "separate")
    else:
        assert (low, high) == ("-", "-")

    prefix, full, freeze, gate = arms
    assert gate == (freeze if reason == "separate" else full)
    assert prefix.depth == freeze.depth <= full.depth
    assert prefix.rows <= min(full.rows, freeze.rows)
    assert len(regrets) <= width
    if width == 1:
        assert len(set(arms)) == 1
    elif len(regrets) > 1:
        cases.append(
            [
                task,
                str(stream),
                str(offset),
                reason,
                *(str(d.action) for d in arms),
                str(full.regret - prefix.regret),
                str(freeze.regret - full.regret),
            ]
        )
    return width, reason, arms


def matched(totals, strata):
    # Expected cost and regret of a random subset of exactly the same
    # size. Every root in a stratum has inclusion probability m / n.
    for label, groups in strata.items():
        regret = saved = 0.0
        for group in groups.values():
            p = group["frozen"] / group["active"]
            regret += p * group["regret"]
            saved += p * group["saved"]
        totals[f"gate - {label}"] = totals["gate - full"] - regret
        totals[f"{label} rows saved"] = saved


def analyze(rows, task, cases):
    fits = defaultdict(list)
    counts = Counter()
    strata_results = defaultdict(Counter)
    widths = defaultdict(Counter)
    start = len(cases)
    tied_cases = 0
    worst = (0.0, None)
    for stream in range(32):
        totals = Counter()
        strata = {"random": defaultdict(Counter), "conditional": defaultdict(Counter)}
        for offset in range(128):
            key = task, stream, offset
            width, reason, arms = decisions(rows, key, cases)
            prefix, full, freeze, gate = arms
            line = strata_results[reason]
            line["roots"] += 1
            widths[reason][width] += 1
            if len({d.action for d in arms}) > 1:
                regrets = [d.regret for d in arms]
                tied_cases += max(regrets) - min(regrets) <= EPS
            for name, d in zip(ARMS, arms):
                totals[f"{name} rows"] += d.rows
                totals[f"{name} regret"] += d.regret
            for name, a, b in (
                ("gate - full", gate, full),
                ("gate - freeze", gate, freeze),
                ("freeze - full", freeze, full),
            ):
                diff = a.regret - b.regret
                totals[name] += diff
                counts[name, side(diff)] += 1
                counts[name, "changed"] += a.action != b.action
            if gate.regret - full.regret > worst[0]:
                worst = gate.regret - full.regret, (stream, offset)

            # How often does a useful or harmful change from the very
            # same prefix disappear under a cap? Include all ties.
            change = side(full.regret - prefix.regret)
            line[change] += 1
            if side(freeze.regret - prefix.regret) == "tie":
                line["erased", change] += 1
            delta = freeze.regret - full.regret
            saved = full.rows - freeze.rows
            line["delta"] += delta
            line["saved"] += saved
            if width > 1:
                tested = reason in ("overlap", "separate")
                for group in (strata["random"][0], strata["conditional"][width, tested]):
                    group["active"] += 1
                    group["frozen"] += reason == "separate"
                    group["regret"] += delta
                    group["saved"] += saved
        matched(totals, strata)
        saved = totals["full rows"] - totals["gate rows"]
        available = totals["full rows"] - totals["freeze rows"]
        totals["gate rows saved"] = saved
        # A different random control matches expected recurrent work,
        # even if its expected number of frozen roots differs.
        if available > 0 and 0 <= saved <= available:
            p = saved / available
            totals["gate - row matched"] = totals["gate - full"] - p * totals["freeze - full"]
        for name, total in totals.items():
            fits[name].append(total / 128)

    print(task, "worst gate - full loss and case", worst)
    print("disagreements", len(cases) - start, "all tied", tied_cases)
    for reason in REASONS:
        r = strata_results[reason]
        print(
            reason,
            r["roots"],
            "widths",
            dict(sorted(widths[reason].items())),
            "wins/losses/ties",
            *(r[tag] for tag in ("win", "loss", "tie")),
            "erased wins/losses",
            r["erased", "win"],
            r["erased", "loss"],
            f"sum(freeze - full)={r['delta']:+.9g} rows_saved={r['saved']}",
        )
    for name in ("gate - full", "gate - freeze", "freeze - full"):
        print(
            name,
            "changed/win/tie/loss",
            *(counts[name, key] for key in ("changed", "win", "tie", "loss")),
        )
    if len(fits.get("gate - row matched", [])) != 32:
        fits.pop("gate - row matched", None)
        print("row matching infeasible in at least one fit, comparison omitted")
    for name, values in sorted(fits.items()):
        avg, se = mean_se(values)
        print(f"{name}: {avg:+.9g} ± {se:.5g}")
    assert sum(s["roots"] for s in strata_results.values()) == 4096
    print("gate rows relative to full", fmean(fits["gate rows"]) / fmean(fits["full rows"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    rows = records(args.log)
    cases = [
        ["task", "stream", "offset", "reason", *ARMS, "full_minus_prefix", "freeze_minus_full"]
    ]
    for task in TASKS:
        analyze(rows, task, cases)
    assert next(rows, None) is None
    if args.write_index:
        with INDEX.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(cases)
    with INDEX.open(encoding="utf-8") as file:
        assert list(csv.reader(file)) == cases
    print("indexed disagreements", len(cases) - 1)


if __name__ == "__main__":
    main()
