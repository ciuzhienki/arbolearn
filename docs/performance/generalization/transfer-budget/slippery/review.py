"""Evaluate complete root votes on the slippery cliff, in primitive time."""

import csv
import lzma
import math
import statistics
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / "bench/compare"))

from training.quality.cliff import cliff_step

PANELS = (3277001, 3387001)
RULES = ("full", "first", "any", "oracle")
LIVE = range(37)
# States 37..46 mean continuing the skill in physical cells 25..34.
GOAL = 47


def require(ok, note):
    if not ok:
        raise ValueError(note)


@cache
def edge(s, command):
    intended = 1 if command == 4 else 3 - command
    slips = [cliff_step(s, (intended + i) % 4) for i in (-1, 0, 1)]
    dest = tuple(t + 12 if command == 4 and 25 <= t <= 34 else t for t, _ in slips)
    falls = sum(r == -100 for _, r in slips)
    return *dest, falls


def read(line):
    label, seed, state, library, budget, count, remainder, original, *columns = line
    seed, s, menu, cap, n, tail, full = map(
        int, (seed, state, library, budget, count, remainder, original)
    )
    require(
        label == "slip" and s in LIVE and menu in (0, 1) and cap in (96, 768), "root"
    )
    require(0 <= tail < 24 and 0 < n <= cap - tail <= 24 * n, "primitive budget")
    width = 4 + int(menu and 24 <= s <= 33)
    candidates, seen = [], set()
    for i in range(0, len(columns), 5):
        action, visits, value, first, total = columns[i : i + 5]
        a, k, mean, hit, falls = (
            int(action),
            int(visits),
            float(value),
            int(first),
            int(total),
        )
        require(0 <= a < width and a not in seen and k > 0, "invalid visit")
        seen.add(a)
        require(hit in (0, 1) and hit <= falls <= k - 1 + hit, "initial fall count")
        possible = edge(s, a)[-1] > 0
        require(possible or falls == 0, "impossible observed fall")
        require(-2400 <= mean <= -1, "invalid search mean")
        candidates.append((a, k, mean, hit, falls, possible))
    require(sum(row[1] for row in candidates) == n, "visit total")
    # max keeps the first vote when tied on visits and return.
    choices = []
    fallback = []
    for column in (None, 3, 4, 5):
        keep = [v for v in candidates if column is None or not v[column]]
        fallback.append(int(not keep))
        choices.append(max(keep or candidates, key=lambda v: v[1:3])[0])
    require(choices[0] == full, "changed ordinary vote")
    return (seed, menu, cap, s), (choices, fallback)


def decisions():
    records = {}
    with lzma.open(HERE / "votes.csv.xz", "rt") as f:
        for line in csv.reader(f):
            key, value = read(line)
            require(key not in records, "duplicate root")
            records[key] = value
    require(len(records) == 2 * 128 * 2 * 2 * 37, "incomplete panels")
    return records


def policy(commands):
    return [edge(s, a) for s, a in zip(LIVE, commands, strict=True)] + [
        edge(s, 4) for s in range(25, 35)
    ]


def values(commands, horizon=64):
    transitions = policy(commands)
    score = [0.0] * 48
    goal = [0.0] * 47 + [1.0]
    falls = [0.0] * 48
    for _ in range(horizon):
        r, g, f = [], [], []
        for i, j, k, hits in transitions:
            r.append(-1 - 33 * hits + (score[i] + score[j] + score[k]) / 3)
            g.append((goal[i] + goal[j] + goal[k]) / 3)
            f.append((hits + falls[i] + falls[j] + falls[k]) / 3)
        score, goal, falls = r + [0.0], g + [1.0], f + [0.0]
    for s in LIVE:
        steps = -score[s] - 99 * falls[s]
        require(1 - 1e-10 <= steps <= horizon + 1e-10 and 0 <= goal[s] <= 1, "horizon")
    return list(zip(score[:37], goal[:37], falls[:37], strict=True))


def forward(commands, starts, horizon=64):
    """A second evaluation propagates probability and charges surviving mass."""
    transitions = policy(commands)
    p = [int(s in starts) / len(starts) for s in range(48)]
    steps = falls = 0.0
    for _ in range(horizon):
        steps += sum(p[:47])
        nxt = [0.0] * 47 + [p[GOAL]]
        for s, (i, j, k, hits) in enumerate(transitions):
            mass = p[s] / 3
            nxt[i] += mass
            nxt[j] += mass
            nxt[k] += mass
            falls += mass * hits
        p = nxt
    require(abs(sum(p) - 1) < 1e-10, "missing probability")
    return -steps - 99 * falls, p[GOAL], falls


def results():
    roots = decisions()
    rows = defaultdict(list)
    for first in PANELS:
        for menu in (0, 1):
            for cap in (96, 768):
                for seed in range(first, first + 128):
                    entries = [roots[seed, menu, cap, s] for s in LIVE]
                    baseline = None
                    for index, name in enumerate(RULES):
                        actions = tuple(choices[index] for choices, _ in entries)
                        fallbacks = sum(f[index] for _, f in entries)
                        changed = sum(
                            choices[0] != choices[index] for choices, _ in entries
                        )
                        risky = sum(edge(s, a)[-1] > 0 for s, a in enumerate(actions))
                        states = values(actions)
                        scores = tuple(map(statistics.fmean, zip(*states, strict=True)))
                        reset = states[36]
                        if seed == first:
                            for starts, expected in ((LIVE, scores), ((36,), reset)):
                                actual = forward(actions, starts)
                                require(
                                    all(
                                        abs(x - y) < 1e-9
                                        for x, y in zip(expected, actual, strict=True)
                                    ),
                                    "forward/backward disagreement",
                                )
                        if index == 0:
                            baseline = states
                        gains = [
                            now[0] - old[0]
                            for old, now in zip(baseline, states, strict=True)
                        ]
                        lower = sum(x < -1e-10 for x in gains)
                        rows[first, menu, cap, name].append(
                            (
                                *scores,
                                *reset,
                                statistics.fmean(gains),
                                lower,
                                risky,
                                changed,
                                fallbacks,
                            )
                        )
    return rows


def main():
    print(
        "first\tmenu\tcap\trule\treturn\tgoal\tfalls\treset_return\treset_goal\treset_falls\tdelta\tse\twins\tties\tlosses\tlower_starts\trisky_roots\tchanges\tfallbacks"
    )
    for key, rows in results().items():
        require(len(rows) == 128, "sample count")
        columns = list(zip(*rows, strict=True))
        changes = columns[6]
        wins = sum(x > 1e-10 for x in changes)
        losses = sum(x < -1e-10 for x in changes)
        errors = statistics.stdev(changes) / math.sqrt(len(rows))
        print(
            *key,
            *(f"{statistics.fmean(c):.9f}" for c in columns[:7]),
            f"{errors:.9f}",
            wins,
            128 - wins - losses,
            losses,
            *map(sum, columns[7:]),
            sep="\t",
        )


if __name__ == "__main__":
    main()
