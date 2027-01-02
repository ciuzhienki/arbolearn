"""Independent exact evaluation over both outcomes of every decision."""

from functools import cache
from typing import NamedTuple

from records import require

CONTEXTS = (0, 4, 8, 12, 16, 2, 6, 10, 14, -1, 17)
RANGES = {
    "seeds": (0, 30),
    "inside": (30, 54),
    "outside": (54, 66),
    "shift": (0, 30),
    "transfer": (0, 30),
}
EPS = 1e-10
GAMMA = 0.95


def law(task, row, action, shift=False):
    x, stage, good = CONTEXTS[row // 6] / 16, row // 2 % 3, row % 2
    a = action
    if task == "dispatch":
        p = 0.35 + 0.2 * good - 0.25 * x + (0.09 + 0.16 * x) * a
        base = -0.08 * a**2 - 0.06 * a - 0.08 * (1 - good)
        benefit = 1 + 0.15 * stage
    elif task == "reserve":
        p = 0.8 - 0.18 * x + 0.12 * good - (0.06 + 0.22 * x) * a
        benefit = 0.25 + 0.25 * stage
        base = (0.14 + 0.055 * x) * a - 0.03 * a * (a - 1) + 0.38 * good - benefit
    elif task == "service":
        p = 0.19 + 0.44 * good - 0.12 * x
        p += (0.28 - 0.10 * good) * (a > 0) + (0.26 - 0.15 * good) * (a == 2)
        base = -(0, 0.19, 0.44)[a] + 0.12 * good - 0.1 * stage
        benefit = 0.6 + 0.4 * x
    else:
        raise ValueError(task)
    if shift:
        p = 0.65 * p + 0.1
    require(0 < p < 1, "probability range")
    return p, base + p * benefit


def best(a, b, c):
    if a >= b and a >= c:
        return 0, a - max(b, c)
    if b >= c:
        return 1, b - max(a, c)
    return 2, c - max(a, b)


def orientation(x):
    return (x > EPS) - (x < -EPS)


@cache
def table(task, split):
    start, end = RANGES[split]
    if split == "transfer":
        task = "service"
    rows = []
    values = [0.0] * (end - start + 2)
    for i in reversed(range(end - start)):
        row = i + start
        following = i // 2 * 2 + 2
        discount = GAMMA if row % 6 < 4 else 0.0
        outcomes = []
        q = []
        for action in range(3):
            p, r = law(task, row, action, split == "shift")
            low = discount * (1 - p)
            high = discount * p
            outcomes.append((r, low, high))
            q.append(r + low * values[following] + high * values[following + 1])
        values[i] = max(q)
        regret = tuple(values[i] - x for x in q)
        gaps = (q[0] - q[1], q[0] - q[2], q[1] - q[2])
        truth = tuple(map(orientation, gaps))
        rows.append((i, 3 * row, following, outcomes, regret, truth, best(*q)[1]))
    return tuple(rows)


class Score(NamedTuple):
    value: float
    regret: float
    agreement: float
    optimal: float
    near: float
    error: float
    actions: bytes


def score(predictions, rows):
    n = len(rows)
    actions = bytearray(n)
    values = [0.0] * (n + 2)
    regret = agreement = error = 0.0
    optimal = near = pairs = 0
    for i, offset, following, outcomes, costs, truth, gap in rows:
        a, b, c = predictions[offset : offset + 3]
        choice, predicted = best(a, b, c)
        actions[i] = choice
        r, low, high = outcomes[choice]
        values[i] = r + low * values[following] + high * values[following + 1]
        missed = costs[choice]
        regret += missed
        optimal += missed <= EPS
        near += missed <= 0.005 + EPS
        error += abs(gap - predicted)
        for order, diff in zip(truth, (a - b, a - c, b - c), strict=True):
            if order:
                pairs += 1
                agreement += 0.5 if diff == 0 else order * diff > 0
    return Score(
        sum(values) / n,
        regret / n,
        agreement / pairs,
        optimal / n,
        near / n,
        error / n,
        bytes(actions),
    )


def start_values(actions, rows):
    values = [0.0] * (len(rows) + 2)
    for i, _, following, outcomes, *_ in rows:
        r, low, high = outcomes[actions[i]]
        values[i] = r + low * values[following] + high * values[following + 1]
    return values[:-2]
