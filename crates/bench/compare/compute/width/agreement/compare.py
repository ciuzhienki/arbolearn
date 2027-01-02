"""Paired analysis. An entire market, including its eight starts, is one unit."""

import math
from dataclasses import dataclass
from functools import cache
from itertools import product
from statistics import fmean, stdev

from jobs import BACKUPS, BUDGETS, CONTROLS, METHODS, SIZES, require

BANDS = (0, *BUDGETS)


@cache
def critical(df):
    """Two-sided Bonferroni critical value for four t intervals, integer df."""
    if df < 1:
        raise ValueError("no degrees of freedom")

    def integral(angle):
        # With t = sqrt(df) tan(angle), density is proportional to cos(angle)^(df-1).
        s, c = math.sin(angle), math.cos(angle)
        k = df - 1
        value = s if k % 2 else angle
        for power in range(2 + k % 2, k + 1, 2):
            value = (s * c ** (power - 1) + (power - 1) * value) / power
        return value

    low, high = 0.0, math.pi / 2
    target = (1 - 0.05 / 4) * integral(high)
    for _ in range(60):
        mid = (low + high) * 0.5
        if integral(mid) < target:
            low = mid
        else:
            high = mid
    return math.sqrt(df) * math.tan(high)


def cases(sample, budget):
    return product(
        range(len(sample.menu)), (0, 1), (0, 1), BUDGETS if budget == 0 else (budget,)
    )


def select(group):
    family = group[0].family
    chosen = {}
    for method in BACKUPS:

        def score(root, method=method):
            return math.fsum(
                u.value(i, method + "." + root) for u in group for i in cases(u, 0)
            )

        chosen[method] = max(CONTROLS[family], key=score)
    return chosen


def matrix(group, method, budget):
    decisions = visits = rows = moves = ns = peaks = optimal = admitted = tried = (
        supported
    ) = 0
    scores = []
    regrets = []
    for u in group:
        for i in cases(u, budget):
            p = u.plays[i, method]
            q = u.menu[i[0]]
            high = max(q.values())
            win = sum(1 << a for a, x in q.items() if x == high)
            decisions += 1
            visits += p.visits
            rows += p.rows
            moves += p.moves
            ns += p.ns
            peaks += p.peak
            admitted += bool(win & p.admitted)
            tried += bool(win & p.tried)
            supported += p.admitted.bit_count()
            optimal += q[p.action] == high
            scores.append(q[p.action])
            regrets.append(high - q[p.action])
    return (
        method,
        len(group),
        decisions,
        fmean(scores),
        fmean(regrets),
        optimal,
        supported,
        admitted,
        tried,
        visits,
        peaks,
        rows,
        moves,
        ns,
    )


@dataclass(frozen=True)
class Effect:
    gain: float
    se: float
    costly: bool
    unsafe: bool

    def screen(self, other):
        return (
            self.gain >= 0.0025
            and self.gain > self.se
            and other.gain >= -0.0025
            and not self.costly
            and not self.unsafe
        )


def contrast(group, left, right, budget, primary):
    unit_means = []
    extremes = []
    decisions = changed = wins = losses = bad = good = 0
    x_rows = y_rows = x_steps = y_steps = x_ns = y_ns = 0
    limit = 1 if group[0].family == "G" else 1 / 16
    for u in group:
        changes = []
        for i in cases(u, budget):
            x, y = u.plays[i, left], u.plays[i, right]
            diff = u.value(i, left) - u.value(i, right)
            changes.append(diff)
            changed += x.action != y.action
            wins += diff > 0
            losses += diff < 0
            good += diff >= limit
            bad += diff <= -limit
            decisions += 1
            x_rows += x.rows
            y_rows += y.rows
            x_steps += x.moves
            y_steps += y.moves
            x_ns += x.ns
            y_ns += y.ns
            extremes.append((diff, u.index, *i, x.action, y.action))
        unit_means.append(fmean(changes))
    n = len(group)
    gain = fmean(unit_means)
    se = stdev(unit_means) / math.sqrt(n)
    radius = critical(n - 1) * se
    bounds = (gain - radius, gain + radius) if primary else ("-", "-")
    costly = (
        100 * x_rows > 105 * y_rows
        or 100 * x_steps > 105 * y_steps
        or 100 * x_ns > 115 * y_ns
    )
    unsafe = 100 * bad > 2 * decisions
    result = Effect(gain, se, costly, unsafe)
    detail = (
        left,
        right,
        n,
        decisions,
        gain,
        se,
        *bounds,
        min(unit_means),
        min(extremes)[0],
        max(extremes)[0],
        changed,
        wins,
        losses,
        good,
        bad,
        good / decisions,
        bad / decisions,
        good / changed if changed else "-",
        bad / changed if changed else "-",
        x_rows,
        y_rows,
        x_steps,
        y_steps,
        x_ns,
        y_ns,
    )
    return result, detail, min(extremes), max(extremes)


def show(value):
    if isinstance(value, float):
        return f"{value:.10f}"
    return str(value)


def table(rows):
    return "".join("\t".join(map(show, row)) + "\n" for row in rows)


def sheet(columns):
    return [columns.split()]


class Report:
    def __init__(self):
        self.matrix = sheet(
            "stage task budget method units decisions value regret best menu admitted tried visits peak rows moves ns"
        )
        self.effects = sheet(
            "stage task budget comparison left right units pairs gain se low high worst_unit worst best changed gains harms severe_gains severe_losses gain_rate loss_rate gain_per_change loss_per_change left_rows right_rows left_moves right_moves left_ns right_ns"
        )
        self.cases = sheet(
            "stage task comparison left right side gain unit slot prior rich budget action_left action_right"
        )
        self.gates = sheet(
            "stage task comparison left right gain se other_gain cost_ok risk_ok filter both_positive repeat"
        )
        self.costs = sheet(
            "stage task units distinct prior_overlap setup_ns forecast_actions forecast_outcomes solver_actions solver_outcomes solve_ns format_ns"
        )
        self.selected = sheet("task method fixed")
        self.history = {}
        self.terms = set()
        self.winners = set()

    def inspect(self, stage, group):
        f = group[0].family
        count = len(group)
        markets = count if f == "S" else 0
        unique = {(f, u.key) for u in group}
        self.costs.append(
            (
                stage,
                f,
                count,
                len(unique),
                len(unique & self.terms),
                sum(u.build_ns for u in group),
                40 * markets,
                80 * markets,
                sum(u.actions for u in group),
                240 * markets,
                sum(u.solve_ns for u in group),
                sum(u.format_ns for u in group),
            )
        )
        self.terms.update(unique)
        for b, m in product(BANDS, METHODS[f]):
            self.matrix.append((stage, f, b, *matrix(group, m, b)))

    def score(self, stage, group):
        require(stage in ("screen", "validation") and group, "empty group or stage")
        family = group[0].family
        require(
            len(group) == SIZES[family]
            and all((u.family, u.index) == (family, i) for i, u in enumerate(group)),
            "incomplete or unsorted units",
        )
        require(
            (stage == "screen") == (family not in self.history),
            "missing or repeated selection",
        )
        if stage == "screen":
            split = len(group) // 3
            training, group = group[:split], group[split:]
            chosen = select(training)
            self.history[family] = chosen
            self.selected.extend((family, m, k) for m, k in chosen.items())
            self.inspect("tune", training)
        self.inspect(stage, group)
        chosen = self.history[family]
        results = {}
        for m, kind, b in product(BACKUPS[1:], ("default", "tuned"), BANDS):
            left = m + "." + ("T16" if kind == "default" else chosen[m])
            right = "Mean." + ("T16" if kind == "default" else chosen["Mean"])
            main = m == "Pair" and b == 0
            result, detail, worst, best = contrast(group, left, right, b, main)
            self.effects.append((stage, family, b, kind, *detail))
            if b == 0:
                for side, case in (("worst", worst), ("best", best)):
                    self.cases.append((stage, family, kind, left, right, side, *case))
            if m == "Pair":
                results[kind, b] = (result, left, right)
        for kind, other in (("default", "tuned"), ("tuned", "default")):
            effect, x, y = results[kind, 0]
            control = results[other, 0][0]
            ok = effect.screen(control)
            both = all(results[kind, b][0].gain > 0 for b in BUDGETS)
            repeat = ok and both and (family, kind) in self.winners
            self.gates.append(
                (
                    stage,
                    family,
                    kind,
                    x,
                    y,
                    effect.gain,
                    effect.se,
                    control.gain,
                    int(not effect.costly),
                    int(not effect.unsafe),
                    int(ok),
                    int(both),
                    int(repeat),
                )
            )
            if stage == "screen" and ok:
                self.winners.add((family, kind))

    def advancing(self):
        return "".join(sorted({f for f, _ in self.winners}))

    def tables(self):
        for name in ("matrix", "effects", "cases", "gates", "costs", "selected"):
            yield name + ".tsv", table(getattr(self, name)).encode()
