"""Rank controls on training starts, then score fresh policies by exact return."""

import itertools
import math
from collections import defaultdict
from functools import cache
from statistics import fmean

from readout import rewards
from targets import (
    BUDGETS,
    EPS,
    FIXED,
    KEY,
    MASKS,
    NAMES,
    PANELS,
    TASKS,
    oracle,
    require,
    text,
)

SPLITS = ("inside", "seeds", "shift")


@cache
def values(task, split):
    """Rebuild discounted values and check the original tasks against the earlier oracle."""
    start, n = (0, 30) if split == "seeds" else (30, 24)
    rows = []
    optimal = [0.0] * (n + 2)
    for i in reversed(range(n)):
        k = start + i
        g = 0.95 if i % 6 < 4 else 0.0
        j = i // 2 * 2 + 2
        model = []
        best = []
        for a in range(3):
            p, r = oracle.law(task, k, a)
            if split == "shift":
                shifted = 0.6 * p + 0.2
                r += (shifted - p) * rewards(task, k)
                p = shifted
            require(0 < p < 1 and math.isfinite(r), "law")
            low, high = g * (1 - p), g * p
            model.append((r, low, high))
            best.append(r + low * optimal[j] + high * optimal[j + 1])
        optimal[i] = max(best)
        regret = tuple(optimal[i] - q for q in best)
        ranks = tuple(
            oracle.orientation(best[a] - best[b]) for a, b in ((0, 1), (0, 2), (1, 2))
        )
        rows.append((i, k * 3, j, model, regret, ranks, oracle.best(*best)[1]))
    if split != "shift":
        require(tuple(rows) == oracle.table(task, split), "old oracle changed")
    return tuple(rows)


def forward(choices, rows):
    mass = [1.0] * len(rows) + [0.0, 0.0]
    terms = []
    for i, _, j, law, *_ in reversed(rows):
        r, lo, hi = law[choices[i]]
        terms.append(mass[i] * r)
        mass[j] += mass[i] * lo
        mass[j + 1] += mass[i] * hi
    return math.fsum(terms) / len(rows)


def evaluate(q, rows):
    result = oracle.score(q, rows)
    value = forward(result.actions, rows)
    require(
        abs(result.value - value) < 1e-12, "inconsistent forward and backward values"
    )
    return result._replace(value=value)


def planner(v, order, table, inside):
    """Fill only missing cells using the visible anchors, then interpolate the solved Q."""
    data = [None] * 90
    for k in range(18):
        avail = [i for i in range(5) if k % 3 in order[6 * i + k // 3][:v]]
        require(bool(avail), "no donor")
        for i in range(5):
            if i in avail:
                data[18 * i + k] = table[18 * i + k]
            else:
                a = max((h for h in avail if h < i), default=avail[0])
                b = min((h for h in avail if h > i), default=avail[-1])
                u = (i - a) / (b - a) if a != b else 0.0
                data[18 * i + k] = tuple(
                    (1 - u) * x + u * y
                    for x, y in zip(table[18 * a + k], table[18 * b + k], strict=True)
                )
    q = [0.0] * 90
    val = [0.0] * 32
    for i in reversed(range(30)):
        j = i // 2 * 2 + 2
        for a in range(3):
            k = 3 * i + a
            r, p = data[k]
            q[k] = r + (
                0.95 * ((1 - p) * val[j] + p * val[j + 1]) if i % 6 < 4 else 0.0
            )
        val[i] = max(q[3 * i : 3 * i + 3])
    if inside:
        q.extend((q[k] + q[k + 18]) / 2 for k in range(72))
    return q


def choose(scores):
    best = max(scores.values())
    return min(k for k, v in scores.items() if best - v <= EPS)


def tune(entries):
    totals = defaultdict(list)
    for job, _, _, pred, _ in entries:
        require(job.panel == "development" and job.task in TASKS[:2], "tuning leak")
        for (v, t, i, a), q in pred.items():
            totals[job.task, v, t, i, a].append(
                evaluate(q, values(job.task, "seeds")).value
            )
    require(
        len(totals) == 2 * 2 * 2 * 11 * 7
        and all(len(x) == PANELS["development"] for x in totals.values()),
        "development size",
    )
    means = {key: fmean(vals) for key, vals in totals.items()}
    rows = [(*KEY, "objective", "average", "value")]
    for (task, v, t, i, a), val in means.items():
        rows.append((task, v, t, NAMES[i], FIXED[a], val))
    fixed = {}
    selected = [(*KEY, "method", "objective", "average")]
    for task, v, t in itertools.product(TASKS, MASKS, BUDGETS):
        sources = TASKS[:2] if task == TASKS[2] else (task,)
        for name, losses in (("K", range(9)), ("R", (9,)), ("E", (10,)), ("H", (0,))):
            key = task, v, t, name
            fixed[key] = i, a = choose(
                {
                    (i, a): fmean(means[s, v, t, i, a] for s in sources)
                    for i, a in itertools.product(losses, range(7))
                }
            )
            selected.append((*key, NAMES[i], FIXED[a]))
    return fixed, text(rows), text(selected)


def metrics(task, v, t, pred, table, arms, blind):
    """Uniform diagnostic records need only actions when no selected readout shares them."""
    for split in SPLITS if blind else ("seeds",):
        rows = values(task, split)
        evaluated = {}
        scores = {}
        uniform = {}
        for name, (i, a) in arms.items():
            if a == 7:
                source = pred.get((v, t, i, 7))
                if source is None:
                    value = evaluate(pred[v, t, i, 0], rows).value
                else:
                    value = forward(
                        source[:30] if split == "seeds" else source[30:], rows
                    )
                uniform[name] = value
            else:
                if (i, a) not in evaluated:
                    evaluated[i, a] = evaluate(pred[v, t, i, a], rows)
                scores[name] = evaluated[i, a]
        scores["P"] = evaluate(table, rows)
        yield split, scores, uniform
