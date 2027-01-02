"""Choose fixed baselines without blind outcomes and summarize the paired pools."""

import math
from collections import defaultdict
from dataclasses import dataclass, field

from inference import holm, paired, upper
from plan import ADAPTIVE, DEFAULT, POOL, SEVERE, fixed, require


def render(header, rows):
    def value(x):
        return format(x, ".9g") if isinstance(x, float) else str(x)

    lines = [header.split(), *rows]
    require(all(len(row) == len(lines[0]) for row in lines), "table shape")
    return "".join("\t".join(map(value, row)) + "\n" for row in lines)


@dataclass
class Cell:
    regret: list = field(default_factory=list)
    returns: list = field(default_factory=list)
    width: int = 0
    admitted: int = 0
    tried: int = 0
    hits: int = 0
    visits: int = 0
    rows: int = 0
    depth: int = 0
    arm: int = 0
    x86: int = 0

    def add(self, inputs, results, elapsed):
        returns = []
        losses = []
        for root, chosen in zip(inputs, results, strict=True):
            score = root.truth[chosen.action]
            returns.append(score)
            losses.append(root.best - score)
            self.width += chosen.mask.bit_count()
            self.admitted += bool(root.optimal & chosen.mask)
            self.tried += bool(root.optimal & chosen.tried)
            self.hits += root.best - score <= 1e-9
            self.visits += chosen.visits
            self.rows += chosen.recurrent
            self.depth += chosen.depth
        self.regret.append(math.fsum(losses) / POOL)
        self.returns.append(math.fsum(returns) / POOL)
        if elapsed:
            self.arm += elapsed[0]
            self.x86 += elapsed[1]

    @property
    def n(self):
        return len(self.regret) * POOL

    @property
    def mean(self):
        return math.fsum(self.regret) / len(self.regret)

    def row(self, budget):
        n = self.n
        return [
            n,
            self.width / n,
            self.admitted,
            self.tried,
            self.hits,
            math.fsum(self.returns) / len(self.returns),
            self.mean,
            self.visits,
            n,
            self.rows,
            budget * n - self.visits,
            self.visits - self.rows,
            self.depth / n,
            self.arm / n / 1000 if self.arm else "-",
            self.x86 / n / 1000 if self.x86 else "-",
        ]


def select(development, validation):
    choices, rows = {}, []
    for task, budget in sorted(development):

        def key(phase, method, cell_id=(task, budget)):
            cell = phase[cell_id][method]
            return cell.mean, cell.rows, method

        shortlist = sorted(fixed(task), key=lambda m: key(development, m))[:4]
        winner = min(shortlist, key=lambda m: key(validation, m))
        choices[task, budget] = winner
        for rank, method in enumerate(shortlist, 1):
            rows.append(
                [
                    task,
                    budget,
                    rank,
                    method,
                    int(method == winner),
                    *key(development, method)[:2],
                    *key(validation, method)[:2],
                ]
            )
    text = render(
        "task B rank method chosen dev_regret dev_rows validation_regret validation_rows",
        rows,
    )
    return choices, text


@dataclass
class Contrast:
    by_panel: dict = field(default_factory=lambda: defaultdict(list))
    cost: list = field(default_factory=list)
    worst: float = 0.0
    where: list = field(default_factory=lambda: ["-"] * 6)
    wins: int = 0
    losses: int = 0
    severe: int = 0
    unsafe: int = 0
    spread: float = 0.0

    def add(self, panel, batch, arm, control):
        deltas = []
        price = 0
        severe = 0
        for i, (root, candidate, baseline) in enumerate(
            zip(
                batch.inputs,
                batch.decisions[arm],
                batch.decisions[control],
                strict=True,
            )
        ):
            delta = root.truth[baseline.action] - root.truth[candidate.action]
            deltas.append(delta)
            price += candidate.recurrent - baseline.recurrent
            self.wins += delta < -1e-9
            self.losses += delta > 1e-9
            severe += delta > SEVERE[batch.task]
            if delta > max(self.worst, 1e-9):
                self.worst = delta
                self.where = [
                    panel,
                    batch.number,
                    i,
                    root.state,
                    baseline.action,
                    candidate.action,
                ]
        self.by_panel[panel].append(math.fsum(deltas) / POOL)
        self.cost.append(price / POOL)
        self.severe += severe
        self.unsafe += severe > 0
        self.spread = max(self.spread, math.fsum(r.span for r in batch.inputs) / POOL)

    def evaluate(self, key, family):
        task, _, arm, name = key
        a, b = (self.by_panel[p] for p in ("blind-a", "blind-b"))
        n = len(a) + len(b)
        require(
            len(a) == len(b) and n == (64 if task == "lake8" else 192),
            "blind pool count",
        )
        effect, cost = paired(a + b), paired(self.cost, 0.0)
        if name in {"default", "tuned"} and task != "lake8":
            family[key, "difference"] = effect.p
            if arm == "stop":
                family[key, "margin"] = paired(a + b, 0.01 * SEVERE[task]).p
                family[key, "savings"] = cost.p
        return [
            n,
            math.fsum(a) / len(a),
            math.fsum(b) / len(b),
            effect.mean,
            effect.lo,
            effect.hi,
            self.wins,
            self.losses,
            self.severe,
            self.unsafe,
            upper(self.unsafe, n),
            (effect.mean * n + self.spread) / (n + 1),
            cost.mean,
            cost.lo,
            cost.hi,
            self.cost.count(0),
            self.worst,
            *self.where,
        ]


def comparisons(fixed_winner):
    for arm in ADAPTIVE:
        yield arm, "default", DEFAULT
        yield arm, "tuned", fixed_winner
    for arm in ("gain", "joint", "bounded"):
        for control in ("even", "split"):
            yield arm, control, control
    yield "stop", "matched", "matched"
    yield "drawn-adaptive", "drawn", "drawn"
    yield "mean-track-16-0", "single", DEFAULT
    yield DEFAULT, "selected", fixed_winner


class Results:
    def __init__(self):
        self.matrix = defaultdict(lambda: defaultdict(Cell))
        self.fit = defaultdict(list)
        self.pairs = defaultdict(Contrast)

    def add(self, panel, batch, choices=None):
        task, budget = batch.task, batch.budget
        if budget == 32:
            self.fit[panel, task].append(batch.fit)
        cells = self.matrix[task, budget]
        for arm, results in batch.decisions.items():
            cells[arm].add(batch.inputs, results, batch.latency.get(arm))
        if choices is not None:
            winner = choices["lake" if task == "lake8" else task, budget]
            for arm, name, control in comparisons(winner):
                self.pairs[task, budget, arm, name].add(panel, batch, arm, control)

    def table(self):
        rows = []
        for (task, budget), cells in sorted(self.matrix.items()):
            for method, cell in sorted(cells.items()):
                rows.append([task, budget, method, *cell.row(budget)])
        return render(
            "task B method roots width admitted tried hits return regret visits initial recurrent expired cached depth arm_us x86_us",
            rows,
        )

    def contrasts(self):
        family = {}
        rows = {
            key: obj.evaluate(key, family) for key, obj in sorted(self.pairs.items())
        }
        require(len(family) == 192, "wrong family size")
        adjusted = holm(family)
        output = []
        for key, row in rows.items():
            probs = [
                adjusted.get((key, field), "-")
                for field in ("difference", "margin", "savings")
            ]
            output.append([*key, *row, *probs])
        return render(
            "task B method control pools A B_panel delta lo hi wins losses severe affected upper stress rows rows_lo rows_hi matched worst panel pool slot state old new holm margin savings",
            output,
        )
