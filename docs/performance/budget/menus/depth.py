"""Summarize all roots from paid_depth_panel and check the action index."""

import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import NamedTuple

TASKS = ("Lake", "Cliff", "Contracts")
ARMS = ("stop", "full", "paid", "control", "extra_open", "extra_cut")
BUDGET = (8, 128, 128, 128, 136, 136)
EPS = 1e-9
PAIRS = (
    ("extra_cut", "extra_open"),
    ("paid", "full"),
    ("paid", "control"),
    ("control", "full"),
    ("paid", "stop"),
    ("full", "stop"),
    ("choice", "full"),
    ("choice", "stop"),
    ("choice", "paid"),
)


class Decision(NamedTuple):
    visits: int
    rows: int
    depth: int
    action: int
    regret: float


def records(filename):
    with Path(filename).open() as f:
        for line in f:
            if line.startswith(("depth_fit,", "depth_choice,", "depth_panel,")):
                row = line.strip().split(",")
                if row[1] != "task":
                    yield row


def side(x):
    return "loss" if x > EPS else "win" if x < -EPS else "tie"


def selector(rows, task, stream, base):
    stop = paid = 0.0
    initials = visits = work = 0
    for seed in range(base + 512, base + 640):
        tag, name, s, key, width, i, v, n, a, b, c = next(rows)
        assert (tag, name, int(s), int(key)) == ("depth_fit", task, stream, seed)
        assert 1 <= int(width) <= 8 and int(i) == int(int(width) > 1)
        assert int(v) == 256 * int(i) and 0 <= int(n) <= int(v)
        assert all(math.isfinite(float(x)) for x in (a, b, c))
        if int(i) == 0:
            assert a == b == c
        stop += float(b) - float(a)
        paid += float(c) - float(a)
        initials += int(i)
        visits += int(v)
        work += int(n)
    choice = "stop" if stop > 0.0 and stop >= paid else "paid" if paid > 0.0 else "full"
    assert next(rows) == ["depth_choice", task, str(stream), choice]
    return choice, initials, visits, work, stop / 128, paid / 128


def decisions(rows, task, stream, seed, choice):
    arms = {}
    widths = set()
    for arm, limit in zip(ARMS, BUDGET):
        tag, name, s, key, width, i, kind, v, n, d, a, r = next(rows)
        assert (tag, name, int(s), int(key), kind) == (
            "depth_panel",
            task,
            stream,
            seed,
            arm,
        )
        width = int(width)
        widths.add(width)
        assert 1 <= width <= 8 and int(i) == int(width > 1)
        x = Decision(int(v), int(n), int(d), int(a), float(r))
        assert 0 <= x.action < (8 if task == "Contracts" else 4)
        assert x.visits == limit * int(i) and 0 <= x.rows <= x.visits
        assert 0 <= x.depth <= x.rows and (x.depth > 0) == bool(int(i))
        assert x.regret >= 0 and math.isfinite(x.regret)
        arms[arm] = x
    assert len(widths) == 1
    first, last = arms["stop"], arms["full"]
    assert arms["extra_open"] == last._replace(
        visits=first.visits + last.visits, rows=first.rows + last.rows
    )
    for arm in ("paid", "extra_cut"):
        assert arms[arm].depth <= first.depth
    for arm in ("paid", "control", "extra_cut"):
        assert (
            first.rows <= arms[arm].rows <= first.rows + arms[arm].visits - first.visits
        )
    if width == 1:
        assert len(set(arms.values())) == 1
    arms["choice"] = arms[choice]
    return arms


def mean_se(xs):
    assert len(xs) == 32
    return fmean(xs), stdev(xs) / math.sqrt(len(xs))


def analyze(rows, task, start, cases):
    panel = "confirm" if start else "discovery"
    per_fit = defaultdict(list)
    costs = defaultdict(list)
    changed = defaultdict(Counter)
    moves = defaultdict(Counter)
    counts = Counter()
    for stream in range(start, start + 32):
        base = 0x6D65_6E75_0000_0000 + TASKS.index(task) * 1_000_000 + stream * 4096
        selection = selector(rows, task, stream, base)
        choice = selection[0]
        counts[choice] += 1
        for key, val in zip(
            ("initial", "visits", "rows", "stop_proxy", "paid_proxy"), selection[1:]
        ):
            costs[key].append(val)
        delta = Counter()
        for seed in range(base + 1024, base + 1152):
            arms = decisions(rows, task, stream, seed, choice)
            old = side(arms["full"].regret - arms["stop"].regret)
            for name, d in arms.items():
                for key, val in zip(
                    ("visits", "rows", "depth", "regret"),
                    (d.visits, d.rows, d.depth, d.regret),
                ):
                    delta[name, key] += val
                new = side(d.regret - arms["stop"].regret)
                moves[name][old, new] += 1
            for a, b in PAIRS:
                diff = arms[a].regret - arms[b].regret
                delta[a, b] += diff
                changed[a, b][side(diff)] += 1
            slots = [
                arms[k].action
                for k in ("stop", "full", "paid", "control", "extra_cut", "choice")
            ]
            if len(set(slots)) > 1:
                key = [task, str(stream), str(seed - base - 1024), *map(str, slots)]
                assert next(cases, None) == key, (task, stream, seed, slots)
        for key, val in delta.items():
            per_fit[key].append(val / 128)
    print(panel, task, "selection frequencies", dict(counts))
    print(
        "  extra validation per fit",
        *(f"{key}={fmean(v):.7g}" for key, v in costs.items()),
    )
    saved = fmean(per_fit["full", "rows"]) - fmean(per_fit["choice", "rows"])
    print(
        "  deployments to recover selector rows vs full",
        fmean(costs["rows"]) / saved if saved > 0 else "never",
    )
    for a, b in PAIRS:
        wins, ties, lost = (changed[a, b][k] for k in ("win", "tie", "loss"))
        m, se = mean_se(per_fit[a, b])
        exposure = [fmean(per_fit[a, k]) for k in ("regret", "visits", "rows", "depth")]
        print(
            f"  {a}-{b}: {wins}/{ties}/{lost} {m:+.8g} ± {se:.3g}  R={exposure[0]:.7g} v={exposure[1]:.4f} rows={exposure[2]:.4f}"
        )
        if (a, b) == ("paid", "full"):
            shifts = [(32 * m - x) / 31 for x in per_fit[a, b]]
            print("  deleting one fit", min(shifts), max(shifts))
    for arm in ("extra_cut", "paid", "choice"):
        v = moves[arm]
        print(
            f"  {arm} by original win/tie/loss: ",
            *(
                tuple(v[a, b] for b in ("win", "tie", "loss"))
                for a in ("win", "tie", "loss")
            ),
        )


def main():
    rows = records(sys.argv[1])
    with Path(__file__).with_name("depth-cases.csv").open(encoding="utf-8") as file:
        cases = csv.reader(file)
        next(cases)
        for task in TASKS:
            for start in (0, 32):
                analyze(rows, task, start, cases)
        assert next(cases, None) is None and next(rows, None) is None


if __name__ == "__main__":
    main()
