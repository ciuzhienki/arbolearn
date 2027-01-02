"""Pick a frozen checkpoint from redacted actions and fresh rollouts only."""

import math
from bisect import bisect_right

SUPPORT = {
    "lake": (0, 0.0, 1.0),
    "cliff": (36, -2000.0, 0.0),
    "inventory": (6, -84.0, 80.0),
}
OLD = (0, 35, 128)
FIELDS = ["case", "task", *(f"policy_{n}" for n in (*OLD, 512))]
FRACTIONS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 7 / 8)


def policy(task, label):
    states = {
        "lake": (0, 1, 2, 3, 4, 6, 8, 9, 10, 13, 14),
        "cliff": range(37),
        "inventory": range(13),
    }
    assert label[0] == "a"
    actions = dict(zip(states[task], map(int, label[1:]), strict=True))
    for s, a in actions.items():
        assert 0 <= a <= (min(4, 12 - s) if task == "inventory" else 3)
    return actions


def step(task, s, a, u):
    if task == "inventory":
        demand = bisect_right((0.10, 0.35, 0.70, 0.90), u)
        sold = min(demand, s + a)
        left = s + a - sold
        return left, sold - (
            0.55 * a + 0.15 * left + 0.3 * (demand - sold) + (0.2 if a else 0)
        )
    lake = task == "lake"
    width = 4 if lake else 12
    direction = (a + int(3 * u) - 1) % 4 if lake else 3 - a
    if direction == 0:
        s -= int(s % width != 0)
    elif direction == 1:
        s += width if s < 3 * width else 0
    elif direction == 2:
        s += int(s % width != width - 1)
    elif s >= width:
        s -= width
    if lake:
        return s, float(s == 15)
    return (36, -100.0) if 37 <= s <= 46 else (s, -1.0)


def rollout(task, actions, tape, start, t=0, prefix=0.0, weight=1.0):
    s = start
    total = prefix
    for i in range(t, len(tape)):
        if s not in actions:
            return total, i - t
        s, r = step(task, s, actions[s], tape[i])
        total += weight * r
        weight *= 0.95
    return total, len(tape) - t


def log_evidence(deltas, width):
    logs = [sum(math.log1p(f * (d / width)) for d in deltas) for f in FRACTIONS]
    top = max(logs)
    return top + math.log(sum(math.exp(x - top) for x in logs) / len(logs))
