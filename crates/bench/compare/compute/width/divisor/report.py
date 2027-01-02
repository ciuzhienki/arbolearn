"""Aggregate exact integer losses, paired contrasts and cost filters."""

import math
import sys
from dataclasses import dataclass
from statistics import fmean, stdev

import schedule
from design import (
    BUDGETS,
    CASES,
    FIXED,
    HERE,
    METHODS,
    SCALE,
    SEVERE,
    SIZES,
    TASKS,
    require,
)

sys.path.insert(0, str(HERE.parent / "agreement"))
try:
    from compare import critical, sheet, table
finally:
    sys.path.pop(0)


def band(b):
    return [c for c in CASES if b == 0 or c[2] == b]


def choose(group):
    costs = {m: sum(u.loss(c, m) for u in group for c in CASES) for m in METHODS}
    winners = {m: min([m + "16", m + "4"], key=costs.get) for m in "TWM"}
    winners["fixed"] = min(FIXED, key=costs.get)
    h = costs["T16"] / (len(group) * len(CASES))
    require(h > 0, "no T16 regret on selection data")
    return winners, h


def row(group, m, b):
    score = loss = hits = admitted = tried = peak = rows = moves = ns = visits = (
        escaped
    ) = 0
    cases = band(b)
    task = group[0].unit.task
    for u in group:
        best = max(u.labels.values())
        winners = sum(1 << a for a, q in u.labels.items() if q == best)
        for c in cases:
            p = u.plays[*c, m]
            value = u.labels[p.action]
            score += value
            loss += best - value
            hits += best == value
            admitted += bool(p.admitted & winners)
            tried += bool(p.tried & winners)
            escaped += m != "Z" and (
                not (p.tried >> p.action & 1) or bool(p.tried & ~p.admitted)
            )
            visits += p.visits
            rows += p.rows
            moves += p.moves
            ns += p.ns
            peak += p.peak
    n = len(group) * len(cases)
    return (
        b,
        m,
        n,
        score / (n * SCALE[task]),
        loss / (n * SCALE[task]),
        hits,
        admitted,
        tried,
        escaped,
        visits,
        rows,
        moves,
        peak,
        ns,
    )


def stability(group, m):
    lost = fixed = changed = worse = better = down = up = count = 0
    task = group[0].unit.task
    for u in group:
        for p, r, _ in band(64):
            x, y = [u.plays[p, r, b, m].action for b in BUDGETS]
            a, b = u.labels[x], u.labels[y]
            top = max(u.labels.values())
            count += 1
            changed += x != y
            lost += a == top and b < top
            fixed += a < top and b == top
            worse += b < a
            better += b > a
            down += a - b >= SEVERE[task]
            up += b - a >= SEVERE[task]
    return m, count, changed, lost, fixed, worse, better, down, up


def direct(group):
    complete = rerank = first = second = 0
    for u in group:
        root, scores = schedule.wspt(u.unit.seed, u.unit.play)
        next_job = max(scores, key=scores.get)
        optimum = max(u.labels.values())
        require(all(v <= u.labels[a] for a, v in scores.items()), "suffix beats oracle")
        complete += optimum - scores[root]
        rerank += optimum - scores[next_job]
        first += optimum - u.labels[root]
        second += optimum - u.labels[next_job]
    n = len(group)
    return n, *(x / (n * SCALE["J"]) for x in (complete, rerank, first, second))


@dataclass(frozen=True)
class Difference:
    units: tuple
    rows: float
    moves: float
    time: float
    excess: float
    harm: float

    @property
    def gain(self):
        return fmean(self.units)

    @property
    def se(self):
        return stdev(self.units) / math.sqrt(len(self.units))

    def bounds(self):
        radius = critical(len(self.units) - 1) * self.se
        return self.gain - radius, self.gain + radius


def combine(parts):
    blocks = zip(*(x.units for x in parts), strict=True)
    return Difference(
        tuple(map(fmean, blocks)),
        *(
            fmean(getattr(x, field) for x in parts)
            for field in ("rows", "moves", "time", "excess", "harm")
        ),
    )


def paired(group, left, right, budget, h):
    task = group[0].unit.task
    cases = band(budget)
    changed = better = worse = good = bad = 0
    rows = base_rows = moves = base_moves = elapsed = base_time = 0
    examples = []
    units = []
    for u in group:
        change = 0
        for c in cases:
            a = u.plays[*c, left]
            b = u.plays[*c, right]
            gain = u.labels[a.action] - u.labels[b.action]
            change += gain
            changed += a.action != b.action
            better += gain > 0
            worse += gain < 0
            good += gain >= SEVERE[task]
            bad += gain <= -SEVERE[task]
            rows += a.rows
            base_rows += b.rows
            moves += a.moves
            base_moves += b.moves
            elapsed += a.ns
            base_time += b.ns
            examples.append((gain / SCALE[task], u.unit.index, *c, a.action, b.action))
        units.append(change / (len(cases) * h))
    n = len(examples)
    result = Difference(
        tuple(units),
        rows / base_rows,
        moves / base_moves,
        elapsed / base_time,
        (bad - good) / n,
        bad / n,
    )
    summary = (
        left,
        right,
        len(units),
        n,
        result.gain * h / SCALE[task],
        result.gain,
        result.se,
        min(examples)[0],
        max(examples)[0],
        changed,
        better,
        worse,
        good,
        bad,
        good / n,
        bad / n,
        good / changed if changed else "-",
        bad / changed if changed else "-",
        result.rows,
        result.moves,
        result.time,
    )
    return result, summary, min(examples), max(examples)


def checks(parts, tuned, budgets):
    main = combine(parts)
    worst = max(x.time for x in parts)
    shared = (
        main.rows <= 1.02
        and main.moves <= 1.03
        and min(x.gain for x in parts) >= -0.10
        and tuned.gain >= -0.02
        and main.excess <= 0.005
        and max(x.excess for x in parts) <= 0.01
        and max(x.harm for x in parts) <= 0.05
    )
    quality = (
        main.gain >= 0.03
        and main.gain > main.se
        and sum(x.gain > 0 for x in parts) >= 2
        and min(x.gain for x in budgets) >= 0
        and main.time <= 1.05
        and worst <= 1.10
    )
    speed = main.time <= 0.92 and main.gain - main.se >= -0.02 and worst <= 1.05
    return shared, shared and quality, shared and speed


class Report:
    def __init__(self):
        self.choices = {}
        self.routes = None
        self.tables = {
            "selected": sheet("task T W M fixed H raw_H"),
            "matrix": sheet(
                "stage task budget method cases mean regret hits admitted tried outside visits rows moves peak ns"
            ),
            "budget": sheet(
                "stage task method pairs changed lost_optimum recovered worse better severe_losses severe_gains"
            ),
            "direct": sheet(
                "stage schedules full_rule full_rerank root_rule root_rerank"
            ),
            "solver": sheet(
                "stage task units redraws labels setup_ns solve_ns format_ns"
            ),
            "pairs": sheet(
                "stage task comparison budget method control units decisions change fraction se worst best changed better worse severe_gains severe_losses up_rate down_rate up_per_change down_per_change rows_ratio moves_ratio time_ratio"
            ),
            "examples": sheet(
                "stage task comparison side change index prior rich budget method_action control_action"
            ),
            "primary": sheet(
                "stage task blocks fraction se lower upper rows_ratio moves_ratio time_ratio excess harm without_task"
            ),
            "gates": sheet(
                "stage fraction se tuned strong low_budget high_budget costs_and_risks quality efficiency confirmed"
            ),
        }

    def export(self):
        return {
            name + ".tsv": table(content).encode()
            for name, content in self.tables.items()
        }

    def inspect(self, stage, groups):
        require(list(groups) == list(TASKS), "task set or order")
        for task, group in groups.items():
            require(
                len(group) == SIZES[stage]
                and all(
                    (x.unit.task, x.unit.index) == (task, i)
                    for i, x in enumerate(group)
                ),
                "missing or unsorted units",
            )
            for method in METHODS:
                self.tables["budget"].append((stage, task, *stability(group, method)))
                for b in (0, *BUDGETS):
                    self.tables["matrix"].append((stage, task, *row(group, method, b)))
            self.tables["solver"].append(
                (
                    stage,
                    task,
                    len(group),
                    sum(x.unit.repeats for x in group),
                    sum(len(x.labels) for x in group),
                    sum(x.setup for x in group),
                    sum(x.solve for x in group),
                    sum(x.formatting for x in group),
                )
            )
            if stage == "selection":
                require(task not in self.choices, "selection repeated")
                w, h = self.choices[task] = choose(group)
                self.tables["selected"].append(
                    (task, w["T"], w["W"], w["M"], w["fixed"], h / SCALE[task], h)
                )
        self.tables["direct"].append((stage, *direct(groups["J"])))
        if stage != "selection":
            self.score(stage, groups)

    def score(self, stage, groups):
        require((stage == "screen") == (self.routes is None), "screen order")
        stats = {}
        for task, group in groups.items():
            w, h = self.choices[task]
            pairs = {
                "primary": ("W16", "T16"),
                "tuned": (w["W"], w["T"]),
                "strong": (w["W"], w["fixed"]),
                "mode": ("M16", "T16"),
                "mode_tuned": (w["M"], w["T"]),
            }
            for label, (x, y) in pairs.items():
                for b in (0, *BUDGETS):
                    result, data, low, high = paired(group, x, y, b, h)
                    self.tables["pairs"].append((stage, task, label, b, *data))
                    stats[task, label, b] = result
                    if b == 0:
                        for name, point in (("worst", low), ("best", high)):
                            self.tables["examples"].append(
                                (stage, task, label, name, *point)
                            )

        def across(label, b=0):
            return combine([stats[t, label, b] for t in TASKS])

        parts = [stats[t, "primary", 0] for t in TASKS]
        main = combine(parts)
        for label, entry in zip((*TASKS, "all"), (*parts, main), strict=True):
            self.tables["primary"].append(
                (
                    stage,
                    label,
                    len(entry.units),
                    entry.gain,
                    entry.se,
                    *entry.bounds(),
                    entry.rows,
                    entry.moves,
                    entry.time,
                    entry.excess,
                    entry.harm,
                    fmean(x.gain for x in parts if x is not entry)
                    if label != "all"
                    else "-",
                )
            )
        tuned = across("tuned")
        budgets = [across("primary", b) for b in BUDGETS]
        shared, quality, speed = checks(parts, tuned, budgets)
        passed = (quality, speed)
        repeated = False
        if stage == "screen":
            self.routes = passed
        else:
            repeated = any(x and y for x, y in zip(self.routes, passed, strict=True))
        self.tables["gates"].append(
            (
                stage,
                main.gain,
                main.se,
                tuned.gain,
                across("strong").gain,
                *(x.gain for x in budgets),
                int(shared),
                int(quality),
                int(speed),
                int(repeated),
            )
        )
