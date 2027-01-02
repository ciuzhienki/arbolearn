"""Seed commitments, clocks, readouts, and predeclared choices."""

import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "missing"))
from masked import BUDGETS, FIXED, TABLES, TASKS, e, require

PANELS = {"development": 64, "screen": 128, "a": 512, "b": 512}
CLOCKS = ("H7", "H14", "H28", "F", "M", "S", "E")
RULES = (*FIXED, *(f"read{n}" for n in range(1, 10)))
GRID = [(c, r) for c in range(6) for r in range(16)] + [(6, 0)]
NAMES = ("S_U", "M_U", "F_U", "H28_U", "E_U", "S*", "M*", "F*", "H28*", "H*")
PAIRS = (
    (0, 1),
    (0, 2),
    (0, 3),
    (5, 6),
    (5, 7),
    (5, 8),
    (5, 9),
    (5, 13),
    (4, 1),
    (0, 4),
)
ALL = (*NAMES, *TABLES, "P*")
EPS = 1e-10


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text(rows):
    def cell(x):
        if isinstance(x, float):
            require(math.isfinite(x), "nonfinite statistic")
            return f"{x:.12g}"
        return str(x)

    return "".join("\t".join(map(cell, row)) + "\n" for row in rows)


def jsonline(obj):
    return (
        json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    )


def seedset(folder, stages):
    """Validate revealed bases before adding offsets. Each base owns a disjoint range."""
    commitments = dict(
        line.split() for line in (HERE / "seeds.sha256").read_text().splitlines()
    )
    require(tuple(commitments) == tuple(PANELS), "seed panels")
    seen = set()
    for stage in stages:
        path = folder / f"{stage}.seeds"
        require(digest(path) == commitments[stage], "seed opening")
        tasks = json.loads(path.read_text())
        require(set(tasks) == set(TASKS), "task opening")
        for task in TASKS:
            bases = tasks[task]
            require(len(bases) == 4 + (stage == "development"), "seed count")
            for x in bases:
                require(
                    type(x) is int
                    and 2**55 <= x < 2**61
                    and x % 4096 == 0
                    and x not in seen,
                    "seed range or collision",
                )
                seen.add(x)
        yield tasks


def gridname(pair):
    c, r = pair
    return f"{CLOCKS[c]}_{RULES[r]}"


def choose(values, candidates):
    high = max(values[k] for k in candidates)
    return next(k for k in candidates if high - values[k] <= EPS)


def tune(scores):
    """Fix readouts only from balanced development returns."""
    out = [("task", "updates", *map(gridname, GRID), *TABLES)]
    lock = [("task", "updates", *NAMES[5:], "P*")]
    fixed = {}
    for task in TASKS:
        for end in BUDGETS:
            cell = scores[task, end]
            require(
                len(cell) == PANELS["development"] and all(len(v) == 100 for v in cell),
                "incomplete development",
            )
            means = [st.fmean(col) for col in zip(*cell, strict=True)]
            out.append((task, end, *means))
            winners = [
                GRID[choose(means, range(16 * c, 16 * c + 16))] for c in (5, 4, 3, 2)
            ]
            winners.append(GRID[choose(means, range(64))])
            planner = choose(means[97:], range(3))
            fixed[task, end] = ([(c, 0) for c in (5, 4, 3, 2, 6)] + winners, planner)
            lock.append((task, end, *map(gridname, winners), TABLES[planner]))
    return fixed, text(out), text(lock)


def jobs(panel, bases, fixed):
    for task in TASKS:
        for offset in range(1, PANELS[panel] + 1):
            seeds = [s + offset for s in bases[task]]
            recipe = [
                GRID if panel == "development" else fixed[task, n][0] for n in BUDGETS
            ]
            request = {
                "seeds": seeds[:4],
                "throughput": task == "throughput",
                "blind": panel in ("a", "b"),
                "witness": offset == 1,
                "rotation": (offset - 1) % 7,
                "recipe": recipe,
            }
            yield task, offset, request, seeds[4] if panel == "development" else None


def exact_table(task, xs):
    return [
        (r + b * p, p if k % 18 < 12 else 0.0)
        for k, (p, r, b) in enumerate(e.laws(task, xs))
    ]


def balanced(task, xs, seed):
    """Independent all-action evaluation. These outcomes never enter training."""
    for k, (p, r, b) in enumerate(e.laws(task, xs)):
        count = sum(e.data.draw(seed, 90 * i + k) < p for i in range(672))
        yield r + b * count / 672, count / 672 if k % 18 < 12 else 0.0


def forward(table, actions):
    mass = [1.0] * len(actions)
    total = 0.0
    for i, a in enumerate(actions):
        reward, p = table[i * 3 + a]
        total += mass[i] * reward
        if i % 6 < 4:
            j = i - i % 2 + 2
            mass[j] += 0.95 * mass[i] * (1 - p)
            mass[j + 1] += 0.95 * mass[i] * p
    return total / len(actions)


def backward(table, actions=None):
    """Dynamic programming on a variable number of ordered coordinates."""
    n = len(table) // 3
    values = [0.0] * (n + 2)
    q = [0.0] * (n * 3)
    for i in reversed(range(n)):
        j = i - i % 2 + 2
        for a in range(3):
            k = 3 * i + a
            r, p = table[k]
            q[k] = (
                r
                if i % 6 >= 4
                else r + 0.95 * ((1 - p) * values[j] + p * values[j + 1])
            )
        values[i] = (
            max(q[i * 3 : i * 3 + 3]) if actions is None else q[i * 3 + actions[i]]
        )
    return values[:n], q


def estimate(table, policies):
    for actions in policies:
        mean = e.screen.solve(table, actions)[0]
        require(abs(mean - forward(table, actions)) < 1e-12, "development return")
        yield mean


def outside(actions, visible):
    return sum(a != v for a, v in zip(actions, visible, strict=True)) / len(actions)


def metrics(table, q, actions, pred, visible):
    values = backward(table, actions)[0]
    mean = st.fmean(values)
    require(abs(mean - forward(table, actions)) < 1e-12, "policy return")
    regret = []
    agreements = []
    errors = []
    for i, a in enumerate(actions):
        ref = q[3 * i : 3 * i + 3]
        regret.append(max(ref) - ref[a])
        if pred is not None:
            scores = pred[3 * i : 3 * i + 3]
            errors.append(abs(e.oracle.best(*ref)[1] - e.oracle.best(*scores)[1]))
            for left, right in ((0, 1), (0, 2), (1, 2)):
                sign = e.oracle.orientation(ref[left] - ref[right])
                if sign:
                    diff = scores[left] - scores[right]
                    agreements.append(0.5 if diff == 0 else sign * diff > 0)
    return (
        mean,
        st.fmean(values[::6] + values[1::6]),
        st.fmean(regret),
        st.fmean(v <= EPS for v in regret),
        st.fmean(agreements) if agreements else None,
        st.fmean(errors) if errors else None,
        outside(actions, visible) if visible else None,
    )
