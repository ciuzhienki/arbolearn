"""Paired pool inference with simultaneous bounds on severe regressions."""

import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit import Batch
from inference import Estimate, holm
from measure import Contrast, render
from plan import POOL, SEVERE, require
from run import COUNTS

PRIMARY = {"contracts", "stock"}
EXACT = ("anchor", "tuned", "half", "zero", "disagree", "value", "curve", "shift-exact")
SAVE = ("anchor", "tuned", "half", "zero", "curve-save", "shift-save")
SAME = frozenset(("anchor", "tuned", "half"))


def estimate(samples, bound, margin=None):
    n = len(samples)
    center = math.fsum(samples) / n
    require(max(samples) <= bound, "invalid upper bound")
    if min(samples) == max(samples):
        p = 1.0
        if margin is not None and center < margin:
            p = ((bound - margin) / (bound - center)) ** n
        return Estimate(center, center, center, p)
    se = math.sqrt(math.fsum((x - center) ** 2 for x in samples) / (n * (n - 1)))
    half = 1.959963984540054 * se
    if margin is None:
        p = math.erfc(abs(center) / (se * math.sqrt(2)))
    else:
        p = math.erfc((margin - center) / (se * math.sqrt(2))) / 2
    return Estimate(center, center - half, center + half, p)


@cache
def upper(k, n, alpha):
    """Invert the lower binomial tail, starting at its largest included probability."""

    if k == n:
        return 1.0
    if k == 0:
        return 1 - alpha ** (1 / n)
    coefficient = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    low, high = k / n, 1.0
    for _ in range(55):
        p = (low + high) / 2
        mass = math.exp(coefficient + k * math.log(p) + (n - k) * math.log1p(-p))
        total = mass
        for i in range(k, 0, -1):
            mass *= i * (1 - p) / ((n - i + 1) * p)
            total += mass
            if mass <= total * 1e-16:
                break
        if total > alpha:
            low = p
        else:
            high = p
    return high


@dataclass
class Cell:
    roots: int = 0
    visits: int = 0
    rows: int = 0
    skipped: int = 0
    depth: int = 0
    covered: int = 0
    tried: int = 0
    hits: int = 0
    search: int = 0
    overhead: int = 0
    returns: list = field(default_factory=list)
    regrets: list = field(default_factory=list)

    def add(self, inputs, group):
        self.roots += POOL
        self.visits += group.visits
        self.rows += group.rows
        self.search += group.use_ns
        self.overhead += group.assign_ns
        scores, losses = [], []
        for root, d in zip(inputs, group.decisions, strict=True):
            self.skipped += d.visits == 0
            self.depth += d.depth
            self.covered += bool(root.optimal & d.mask)
            self.tried += bool(root.optimal & d.tried)
            score = root.truth[d.action]
            loss = root.best - score
            self.hits += loss <= 1e-9
            scores.append(score)
            losses.append(loss)
        self.returns.append(math.fsum(scores))
        self.regrets.append(math.fsum(losses))

    def values(self, budget):
        return [
            self.roots,
            self.skipped,
            self.covered,
            self.tried,
            self.hits,
            math.fsum(self.returns) / self.roots,
            math.fsum(self.regrets) / self.roots,
            self.visits,
            self.roots * budget - self.visits,
            self.rows,
            self.depth / self.roots,
            self.search / self.roots / 1000,
            self.overhead / self.roots / 1000,
        ]


class Evidence:
    def __init__(self):
        self.cells = defaultdict(Cell)
        self.contrasts = defaultdict(Contrast)

    def add(self, panel, pool, budget, groups):
        phase = "validation" if panel == "validation" else "blind"
        for name, group in groups.items():
            self.cells[phase, pool.task, budget, name].add(pool.inputs, group)
        if phase == "validation":
            return
        batch = Batch(
            pool.task,
            pool.number,
            budget,
            pool.inputs,
            {k: v.decisions for k, v in groups.items()},
            {},
            (),
        )
        for arm, controls in (("exact", EXACT), ("save", SAVE)):
            for control in controls:
                self.contrasts[pool.task, budget, arm, control].add(
                    panel, batch, arm, control
                )

    def matrix(self):
        return render(
            "stage task B policy roots skipped admitted tried hits return regret visits expired rows depth search_us planner_us",
            [[*key, *obj.values(key[2])] for key, obj in sorted(self.cells.items())],
        )

    def paired(self):
        family = {}
        rows = []
        for key, pair in sorted(self.contrasts.items()):
            task, budget, arm, control = key
            a, b = (pair.by_panel[name] for name in ("blind-a", "blind-b"))
            n = len(a) + len(b)
            require(len(a) == len(b) == COUNTS[task], "missing blind pools")
            savings = arm == "save" and control in SAME
            margin = SEVERE[task] / 100 if savings else None
            bound = {"contracts": 9, "stock": 16}.get(task, 1000)
            effect = estimate(a + b, bound, margin)
            cost = estimate(pair.cost, budget, 0.0)
            if task in PRIMARY:
                family[key, "return"] = effect.p
                if savings:
                    family[key, "calls"] = cost.p
            risk = upper(pair.unsafe, n, 0.05 / 56 if task in PRIMARY else 0.05)
            rows.append(
                [
                    *key,
                    n,
                    math.fsum(a) / len(a),
                    math.fsum(b) / len(b),
                    effect.mean,
                    effect.lo,
                    effect.hi,
                    margin if savings else "-",
                    pair.wins,
                    pair.losses,
                    pair.severe,
                    pair.unsafe,
                    risk,
                    math.fsum(pair.cost[: len(a)]) / len(a),
                    math.fsum(pair.cost[len(a) :]) / len(b),
                    cost.mean,
                    cost.lo,
                    cost.hi,
                    pair.cost.count(0),
                    pair.worst,
                    *pair.where,
                ]
            )
        require(len(family) == 68, "wrong number of hypotheses")
        corrected = holm(family)
        for row in rows:
            key = tuple(row[:4])
            row.extend(
                [
                    corrected.get((key, "return"), "-"),
                    corrected.get((key, "calls"), "-"),
                ]
            )
        return render(
            "task B policy control pools A B_panel delta lo hi tolerance wins losses severe affected upper rows_A rows_B rows rows_lo rows_hi matched worst panel pool slot state old new holm_return holm_calls",
            rows,
        )
