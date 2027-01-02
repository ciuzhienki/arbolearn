"""Exact finite-time evaluation in the real dynamics, outside all selectors."""

import statistics
from functools import lru_cache
from typing import NamedTuple

from evidence import LIVE, require
from slippery.review import GOAL, policy


class Scores(NamedTuple):
    reward: float
    goal: float
    catastrophe: float
    falls: float
    clean_goal: float


def average(rows):
    return Scores(*map(statistics.fmean, zip(*rows, strict=True)))


@lru_cache(maxsize=2048)
def values(commands, horizon=64):
    edges = policy(commands)
    reward = [0.0] * 48
    goal = [0.0] * 47 + [1.0]
    catastrophe = [0.0] * 48
    falls = [0.0] * 48
    clean = goal.copy()
    for _ in range(horizon):
        r, g, c, f, w = [], [], [], [], []
        for i, j, k, h in edges:
            r.append(-1 - 33 * h + (reward[i] + reward[j] + reward[k]) / 3)
            g.append((goal[i] + goal[j] + goal[k]) / 3)
            f.append((h + falls[i] + falls[j] + falls[k]) / 3)
            # Every failure returns to 36. Replace its continuation by
            # certainty of ever failing, and zero chance of a clean finish.
            c.append(
                (
                    catastrophe[i]
                    + catastrophe[j]
                    + catastrophe[k]
                    + h * (1 - catastrophe[36])
                )
                / 3
            )
            w.append((clean[i] + clean[j] + clean[k] - h * clean[36]) / 3)
        reward, goal, catastrophe, falls, clean = (
            r + [0.0],
            g + [1.0],
            c + [0.0],
            f + [0.0],
            w + [1.0],
        )
    result = tuple(
        Scores(reward[s], goal[s], catastrophe[s], falls[s], clean[s]) for s in LIVE
    )
    for row in result:
        require(
            0 <= row.goal <= 1 and -1e-10 <= row.clean_goal <= row.goal + 1e-10,
            "goal probabilities",
        )
        require(
            -1e-10 <= row.catastrophe <= min(1.0, row.falls) + 1e-10
            and row.catastrophe + row.clean_goal <= 1 + 1e-10,
            "failure probabilities",
        )
        require(
            1 - 1e-10 <= -row.reward - 99 * row.falls <= horizon + 1e-10, "duration"
        )
    return result


def forward(commands, starts, horizon=64):
    """Propagate probability separately for paths before and after a fall."""
    from slippery.review import cliff_step

    initial = 1 / len(starts)
    active = {(s, False): initial for s in starts}
    reward = goal = catastrophe = falls = clean = 0.0
    for _ in range(horizon):
        new = {}
        for (s, failed), p in active.items():
            a = commands[s] if s < 37 else 4
            state = s if s < 37 else s - 12
            intended = 1 if a == 4 else 3 - a
            for slip in (-1, 0, 1):
                dest, r = cliff_step(state, (intended + slip) % 4)
                q = p / 3
                reward += q * r
                if r == -100:
                    falls += q
                    if not failed:
                        catastrophe += q
                if dest == GOAL:
                    goal += q
                    if not failed:
                        clean += q
                else:
                    resume = dest + 12 if a == 4 and 25 <= dest <= 34 else dest
                    key = resume, failed or r == -100
                    new[key] = new.get(key, 0.0) + q
        active = new
    require(abs(sum(active.values()) + goal - 1) < 1e-10, "probability mass")
    return Scores(reward, goal, catastrophe, falls, clean)
