"""Choose controls on development and test each paired contrast."""

import math
from collections import Counter
from typing import NamedTuple

from oracle import DEN, feedback, labels
from panel import CELLS, MIXED, PRIMARY, SECONDARY, STAGES, require

WEIGHT = math.lcm(*range(1, 15))


class Trial(NamedTuple):
    case: tuple
    decisions: dict
    labels: tuple
    best: int
    optimum: int
    weight: int = WEIGHT

    def score(self, method):
        return self.labels[self.decisions[method].action]

    def regret(self, method):
        return self.score(method).cost - self.best


def score(trials, stage):
    rows = labels()
    counts = Counter((c.cell, c.q, c.state) for c, _ in trials)
    cells = {}
    for case, moves in trials:
        row = rows[case.state, case.q]
        require(moves["Direct"].action == feedback(*case.state), "feedback rule")
        cells.setdefault(case.cell, []).append(
            Trial(
                case,
                moves,
                row,
                min(x.cost for x in row),
                min(x.recourse for x in row),
                WEIGHT // counts[case.cell, case.q, case.state]
                if stage == "validation"
                else WEIGHT,
            )
        )
    return cells


def choose(cells):
    def best(rows, methods):
        return min(methods, key=lambda m: sum(x.regret(m) for x in rows))

    choices = {}
    for cell, rows in cells.items():
        shared = best(
            [x for k in cells if CELLS[k][0] == CELLS[cell][0] for x in cells[k]], MIXED
        )
        choices[cell] = {
            "primary": ["Pairs", best(rows, PRIMARY)],
            "secondary": [shared, best(rows, SECONDARY)],
            "default": [shared, "T16"],
        }
    return choices


def product(x):
    if len(x) <= 32:
        return math.prod(x)
    mid = len(x) // 2
    return product(x[:mid]) * product(x[mid:])


def interval(gains, b, scale=2 * DEN, roots=None):
    """Gains contain sums over both rates, in units of one exact numerator."""
    c = b + 1
    n = len(gains)
    require(all(abs(g) <= b * scale for g in gains), "bound violated")
    base = c * scale
    clear = product([base + g for g in gains]) > 480 * base**n

    def endpoint(sign):
        logs = math.fsum(math.log1p(sign * g / base) for g in gains)
        return sign * c * n / (roots or n) * math.expm1((logs - math.log(480)) / n)

    return endpoint(1), endpoint(-1), clear


def paired(values):
    return list(zip(values[::2], values[1::2], strict=True))


def root_means(blocks, weights):
    grouped = []
    i = 0
    while i < len(blocks):
        r = WEIGHT // weights[i]
        require(
            r > 0
            and weights[i : i + r] == [weights[i]] * r
            and r * weights[i] == WEIGHT,
            "unbalanced repeats",
        )
        grouped.append(sum(blocks[i : i + r]))
        i += r
    return grouped


def measures(rows, m, ref):
    gains = [x.regret(ref) - x.regret(m) for x in rows]
    weights = [x.weight for x in rows]
    weighted = [g * w for g, w in zip(gains, weights, strict=True)]
    pairs = paired(gains)
    mass = weights[::2]
    require(mass == weights[1::2], "rate weighting")
    blocks = [a + b for a, b in paired(weighted)]
    roots = root_means(blocks, mass)
    n = len(roots)
    gross = sum(w for w, p in zip(mass, pairs, strict=True) if min(p) <= -32 * DEN)
    plus = sum(w for w, p in zip(mass, pairs, strict=True) if max(p) >= 32 * DEN)
    extreme = sum(w for w, p in zip(mass, pairs, strict=True) if min(p) < -256 * DEN)
    unit = WEIGHT * DEN
    reasons = []
    if sum(weighted) < n * unit:
        reasons.append("small")
    if 20 * sum(weighted) < sum(x.weight * x.regret(ref) for x in rows):
        reasons.append("relative")
    if gross > (1 if n == 32 else 64) * WEIGHT:
        reasons.append("gross")
    if gross - plus > (1 if n == 32 else 16) * WEIGHT:
        reasons.append("net")
    if extreme * 1024 > n * WEIGHT:
        reasons.append("extreme")
    fields = {}
    for i, rate in enumerate((1, 4)):
        delta = sum(weighted[i::2])
        if delta < 0:
            reasons.append(f"loss{rate}")
        fields[f"gain{rate}"] = delta / (n * unit)
        for field, limit in (("shortfall", 200), ("tail", 4)):
            extra = sum(
                x.weight * (getattr(x.score(m), field) - getattr(x.score(ref), field))
                for x in rows[i::2]
            )
            if limit * extra > n * unit:
                reasons.append(f"{field}{rate}")
            fields[f"{field}{rate}"] = extra / (n * unit)
    total = sum(roots)
    spread = n * sum(x * x for x in roots) - total * total
    sd = math.sqrt(spread / (n * (n - 1))) / (2 * unit)
    se = sd / math.sqrt(n)
    passed = total > 0 and (n - 1) * total * total > spread
    ordered = sorted(roots)
    fields.update(
        {
            "gain": total / (2 * n * unit),
            "deviation": sd,
            "se": se,
            **{f"p{p}": ordered[(n - 1) * p // 100] / (2 * unit) for p in (5, 50, 95)},
            "leave_best_out": (total - max(roots)) / (2 * (n - 1) * unit),
            "wins": sum(g > 0 for g in gains),
            "losses": sum(g < 0 for g in gains),
            "severe_losses": sum(g <= -32 * DEN for g in gains),
            "severe_wins": sum(g >= 32 * DEN for g in gains),
            "loss_blocks": gross / WEIGHT,
            "win_blocks": plus / WEIGHT,
            "extreme_blocks": extreme / WEIGHT,
            "loss_amount": sum(-g for g in gains if g < 0) / DEN,
            "severe_amount": sum(-g for g in gains if g <= -32 * DEN) / DEN,
            "max_loss": max(0, -min(gains)) / DEN,
        }
    )
    return fields, reasons, passed, blocks


def contrast(stage, rows, m, ref):
    fields, reasons, wide, blocks = measures(rows, m, ref)
    direct, guard, _, _ = measures(rows, m, "Direct")
    reasons.extend("direct_" + x for x in guard)
    for baseline in ("Independent", "T16"):
        if sum(x.weight * (x.regret(baseline) - x.regret(m)) for x in rows) < 0:
            reasons.append("behind_" + baseline)
    if stage == "validation":
        low, high, ok = interval(blocks, 127, scale=2 * DEN * WEIGHT, roots=2048)
        if not ok:
            reasons.append("interval")
    else:
        low = high = "NA"
        if not wide:
            reasons.append("se")
    return {
        "method": m,
        "ref": ref,
        "blocks": len(blocks),
        **fields,
        "direct_gain": direct["gain"],
        "low": low,
        "high": high,
        "screen": "+".join(reasons) or "pass",
    }


def tests(stage, cells, choices):
    results = {}
    for cell, rows in cells.items():
        require(
            len(rows) == 2 * STAGES[stage]
            and all(
                (x.case.index, y.case.index, x.case.q, y.case.q) == (i, i, 1, 4)
                for i, (x, y) in enumerate(paired(rows))
            ),
            "block alignment",
        )
        for slot, (method, ref) in choices[cell].items():
            results[cell, slot] = contrast(stage, rows, method, ref)
    return results


def select(cells):
    choices = choose(cells)
    results = tests("development", cells, choices)
    active = {}
    opened = {}
    for cell, slots in choices.items():
        methods = set()
        for family in (("primary",), ("secondary", "default")):
            if all(results[cell, s]["screen"] == "pass" for s in family):
                for s in family:
                    methods.update(slots[s])
                    opened.setdefault(cell, {})[s] = slots[s]
        if methods:
            active[cell] = sorted(methods | {"T16", "Independent"})
    return {"choices": choices, "active": active, "opened": opened}, results
