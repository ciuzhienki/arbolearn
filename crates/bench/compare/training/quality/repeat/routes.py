"""Diagnose policies on frozen CliffWalking scores, separately from training."""

import math

from training.quality import review as replay
from training.quality.cliff import cliff_cycle, cliff_rollout, cliff_step


def distances(scores):
    """Minimize changes and the largest tolerance factor independently."""
    edges = []
    for state, row in scores.items():
        chosen = max(row, key=row.get)
        widths = {a: replay.ATOL + replay.RTOL * abs(q) for a, q in row.items()}
        for action, q in row.items():
            # The chosen interval must reach every competitor's lower end.
            factor = max(
                (other - q) / (widths[action] + widths[a]) for a, other in row.items()
            )
            dest, _ = cliff_step(state, action)
            edges.append((state, dest, int(action != chosen), factor))

    # Removing a cycle cannot increase either cost. A simple path suffices.
    best = {s: (math.inf, math.inf) for s in scores} | {47: (0, 0.0)}
    for _ in scores:
        changed = False
        for state, dest, edit, factor in edges:
            changes, radius = best[state]
            n, limit = best[dest]
            candidate = min(changes, n + edit), min(radius, max(factor, limit))
            if candidate != best[state]:
                best[state] = candidate
                changed = True
        if not changed:
            break
    return best[36]


def estimates(row, worker):
    """Include depth zero and keep the recorded order for every tie."""
    fixture = row["fixture"]
    scores = {
        s: dict(zip(legal, q, strict=True))
        for s, legal, q in zip(
            fixture["live"], fixture["legal"], row[worker]["values"], strict=True
        )
    }
    replay.require(
        row["spec"]["task"] == "cliff"
        and row["spec"]["gamma"] == 0.95
        and set(scores) == set(range(37))
        and all(set(q) == {0, 1, 2, 3} for q in scores.values()),
        "expected the complete deterministic cliff model",
    )
    yield scores
    for _ in range(4):
        values = {s: max(q.values()) for s, q in scores.items()} | {47: 0.0}
        scores = {
            s: {
                a: reward + 0.95 * values[dest]
                for a in q
                for dest, reward in [cliff_step(s, a)]
            }
            for s, q in scores.items()
        }
        yield scores


def diagnose(row, worker):
    levels = list(estimates(row, worker))
    policies = [{s: max(q, key=q.get) for s, q in level.items()} for level in levels]
    changes, radius = distances(levels[0])
    replay.require(
        policies[0] == row["actions"][worker]
        and (changes == 0) == row["goals"][worker],
        "original cliff policy mismatch",
    )
    fixed = {d: cliff_rollout(policies[d]) for d in (0, 1, 2, 4)}
    blocks = {d: cliff_cycle(policies[d:0:-1]) for d in (2, 4)}
    return {
        "changes": changes,
        "factor": radius,
        "fixed": fixed,
        "blocks": blocks,
        "tied_route": distances(levels[4])[1] == 0,
    }
