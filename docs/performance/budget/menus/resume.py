"""Check the independent pilot-reuse experiment and index every action change."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from depth import TASKS, Decision, mean_se, side

BUDGET = {
    "stop": 8,
    "full": 128,
    "paid": 128,
    "control": 128,
    "extra": 136,
    "resume": 128,
}
PAIRS = (
    ("resume", "full"),
    ("paid", "full"),
    ("resume", "paid"),
    ("resume", "extra"),
    ("paid", "control"),
    ("control", "full"),
    ("resume", "stop"),
    ("full", "stop"),
)
HEADER = "resume_panel,task,stream,offset,width,arm,visits,rows,depth,action,regret"
INDEX = Path(__file__).with_name("resume-cases.csv")


def records(filename):
    with filename.open(encoding="utf-8") as file:
        header = False
        for line in file:
            if HEADER in line:
                assert not header
                header = True
            elif line.startswith("resume_panel,"):
                assert header
                yield line.strip().split(",")


def decisions(records, task, stream, offset):
    arms = {}
    widths = set()
    rewards = {}
    count = 8 if task == "Contracts" else 4
    for arm, budget in BUDGET.items():
        _, t, s, i, w, a, visits, rows, depth, action, r = next(records)
        assert (t, int(s), int(i), a) == (task, stream, offset, arm)
        width = int(w)
        widths.add(width)
        assert 1 <= width <= count
        d = Decision(int(visits), int(rows), int(depth), int(action), float(r))
        assert 0 <= d.action < count and math.isfinite(d.regret) and d.regret >= 0
        assert rewards.setdefault(d.action, d.regret) == d.regret
        assert d.visits == budget * (width > 1)
        assert 0 <= d.depth <= d.rows <= d.visits
        assert (d.depth > 0) == (width > 1)
        arms[arm] = d

    assert len(widths) == 1 and len(rewards) <= width
    pilot = arms["stop"]
    frozen = arms["resume"]
    if width == 1:
        assert len(set(arms.values())) == 1
    else:
        assert frozen.depth <= min(8, arms["full"].depth)
        for key in ("paid", "extra", "control"):
            tree = arms[key]
            assert tree.depth <= tree.rows - pilot.rows <= tree.visits - pilot.visits
            if key != "control":
                assert tree.depth <= pilot.depth
        if pilot.depth == frozen.depth:
            assert arms["extra"] == frozen._replace(
                visits=frozen.visits + pilot.visits, rows=frozen.rows + pilot.rows
            )
    return arms


def analyze(records, task, cases):
    by_stream = defaultdict(list)
    outcomes = defaultdict(Counter)
    changed = Counter()
    transitions = Counter()
    counts = Counter()
    for stream in range(32):
        totals = Counter()
        for offset in range(128):
            arms = decisions(records, task, stream, offset)
            slots = [d.action for d in arms.values()]
            if len(set(slots)) > 1:
                cases.append([task, str(stream), str(offset), *map(str, slots)])
            for name, d in arms.items():
                for key in ("visits", "rows", "regret", "depth"):
                    totals[name, key] += getattr(d, key)
            pilot = arms["stop"]
            counts["forced"] += not pilot.visits
            frozen = arms["resume"]
            counts["shallower"] += frozen.depth < pilot.depth
            counts["deeper"] += frozen.depth > pilot.depth
            counts["changed at another depth"] += (
                frozen.action != arms["paid"].action and frozen.depth != pilot.depth
            )
            for left, right in PAIRS:
                a, b = arms[left], arms[right]
                delta = a.regret - b.regret
                totals[left, right] += delta
                outcomes[left, right][side(delta)] += 1
                changed[left, right] += a.action != b.action
            transitions[
                side(arms["full"].regret - pilot.regret),
                side(arms["resume"].regret - pilot.regret),
            ] += 1
        for key, value in totals.items():
            by_stream[key].append(value / 128)

    print(task, dict(counts))
    for name in BUDGET:
        print(
            name,
            *(
                f"{k}={fmean(by_stream[name, k]):.8g}"
                for k in ("visits", "rows", "regret", "depth")
            ),
        )
    sides = ("win", "tie", "loss")
    for pair in PAIRS:
        avg, se = mean_se(by_stream[pair])
        results = "/".join(str(outcomes[pair][s]) for s in sides)
        print(
            f"{'-'.join(pair)} changed={changed[pair]} {results} {avg:+.8g} ± {se:.3g}"
        )
    print("full vs stop → resume vs stop")
    for old in sides:
        print(old, *(transitions[old, new] for new in sides))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    rows = records(args.log)
    cases = [["task", "stream", "offset", *BUDGET]]
    for task in TASKS:
        analyze(rows, task, cases)
    assert next(rows, None) is None
    if args.write_index:
        with INDEX.open("w", encoding="utf-8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(cases)
    with INDEX.open(encoding="utf-8") as file:
        assert list(csv.reader(file)) == cases


if __name__ == "__main__":
    main()
