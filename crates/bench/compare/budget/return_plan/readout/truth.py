"""Check reset returns independently of the search and inspect single-state changes."""

import math
import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "docs/performance/budget"))
from menus.means.oracle import words


@cache
def rates(seed):
    # Task::scenario uses the first eight midpoint draws for contract rates.
    stream = words(seed)
    return tuple(
        min(((next(stream) >> 11) + 0.5) / 2**53, math.nextafter(1.0, 0.0))
        for _ in range(8)
    )


@cache
def transition(cliff, state, action):
    # crates/envs/src/grid.rs numbers the two grids' directions in reverse order.
    width = 12 if cliff else 4
    y, x = divmod(state, width)
    direction = 3 - action if cliff else action
    successors = []
    reward = 0
    for offset in (-1, 0, 1):
        dy, dx = ((0, -1), (1, 0), (0, 1), (-1, 0))[(direction + offset) % 4]
        row, col = y + dy, x + dx
        t = row * width + col if 0 <= row < 4 and 0 <= col < width else state
        if cliff:
            fall = 37 <= t < 47
            reward -= 100 if fall else 1
            if fall:
                t = 36
        else:
            reward += int(t == 15)
        successors.append(t)
    return reward / 3, *successors


@cache
def grid_return(cliff, policy):
    states = (s for s, move in enumerate(policy) if move != "x")
    live = {s: i for i, s in enumerate(states)}
    rows = []
    for s in live:
        reward, *next_states = transition(cliff, s, int(policy[s]))
        rows.append((reward, *(live.get(t, len(live)) for t in next_states)))
    # A final zero stands for all terminals. Each slip has weight gamma / 3.
    values = [0.0] * (len(rows) + 1)
    for _ in range(512):
        prev = values
        values = [r + 0.3 * (prev[a] + prev[b] + prev[c]) for r, a, b, c in rows]
        values.append(0.0)
        if values == prev:
            break
    return values[live[36 if cliff else 0]]


def reset_return(task, seed, policy):
    if task == "Contracts":
        # The first step pays zero. All 511 subsequent payments are forced.
        return 9 * (1 - 0.9**511) * rates(seed)[int(policy[0])]
    return grid_return(task == "Cliff", policy)


def interventions(fit):
    """Switch one state on every visit, holding all remaining choices fixed."""
    for base, other in (
        ("AP", "MP"),
        ("AP", "AQ"),
        ("AP", "AV"),
        ("AP", "AR"),
        ("MP", "MQ"),
        ("MP", "MV"),
        ("MP", "MR"),
    ):
        a, b = fit["p" + base], fit["p" + other]
        for s, (x, y) in enumerate(zip(a, b, strict=True)):
            if x == y:
                continue
            adopt = a[:s] + y + a[s + 1 :]
            revert = b[:s] + x + b[s + 1 :]
            yield {
                "seed": fit["seed"],
                "base": base,
                "other": other,
                "state": s,
                "from": x,
                "to": y,
                "adopt": grid_return(True, adopt) - grid_return(True, a),
                "revert": grid_return(True, revert) - grid_return(True, b),
            }
