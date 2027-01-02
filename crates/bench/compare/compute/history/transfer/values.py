"""Direct transfer on the original state space. No training or model selection."""

import itertools
import math
from functools import cache

from panel import oracle, require

TARGETS = ("service", "maintenance")


def law(task, r, a):
    if task != "maintenance":
        return oracle.law(task, r, a)
    x = oracle.CONTEXTS[r // 6] / 16
    t = r // 2 % 3
    s = r % 2
    p = 1 - (0.25 + 0.35 * x + 0.20 * (1 - s)) * 0.6**a
    require(0 < p < 1, "invalid maintenance transition")
    return p, 0.36 * s + 0.75 * p - 0.19 * a - 0.7 * (1 - p) * (t == 2)


@cache
def table(task, start, n):
    return tuple(law(task, r, a) for r in range(start, start + n) for a in range(3))


def per_start(task, start, actions):
    n = len(actions)
    outcomes = table(task, start, n)
    values = [0.0] * n
    for i in reversed(range(n)):
        p, values[i] = outcomes[3 * i + actions[i]]
        if i % 6 < 4:
            j = i // 2 * 2 + 2
            values[i] += oracle.GAMMA * ((1 - p) * values[j] + p * values[j + 1])
    return values


def payoff(task, start, actions):
    return math.fsum(per_start(task, start, actions)) / len(actions)


def forward(task, start, actions):
    """Independently propagate discounted occupancy and evaluate both target reward formulas."""
    n = len(actions)
    mass = [1 / n] * n
    total = 0.0
    costs = (0.0, 0.19, 0.44)
    for i, a in enumerate(actions):
        r = i + start
        x = oracle.CONTEXTS[r // 6] / 16
        stage = r % 6 // 2
        s = r % 2
        if task == "service":
            p = (
                (0.19, 0.63)[s]
                - 0.12 * x
                + ((0.0, 0.28, 0.54), (0.0, 0.18, 0.29))[s][a]
            )
            reward = 0.12 * s - 0.1 * stage - costs[a] + p * (0.6 + 0.4 * x)
        elif task == "maintenance":
            failure = ((0.45, 0.25)[s] + 0.35 * x) * (1.0, 0.6, 0.36)[a]
            p = 1 - failure
            reward = (
                0.36 * s - 0.19 * a + 0.75 - failure * (1.45 if stage == 2 else 0.75)
            )
        else:
            p, reward = oracle.law(task, r, a)
        total += reward * mass[i]
        if stage < 2:
            nxt = i + (2 - s)
            mass[nxt] += 0.95 * mass[i] * (1 - p)
            mass[nxt + 1] += 0.95 * mass[i] * p
    return total


def order(a, b):
    matches = pairs = 0
    for i, j in itertools.combinations(range(3), 2):
        first = oracle.orientation(a[i] - a[j])
        second = oracle.orientation(b[i] - b[j])
        if first and second:
            pairs += 1
            matches += first == second
    return matches, pairs
