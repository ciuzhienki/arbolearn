"""Budget-specific selection, paired scores, and diagnostics."""

from collections import defaultdict
from functools import cache
from itertools import product
from math import exp, lgamma, pi, sqrt
from statistics import fmean, stdev

from methods import FIXED, TREES, WORKER, challengers, python_methods
from tasks import BUDGETS, CASES, SCALE, TASKS, require

HEADERS = {
    "choices": "budget family choice candidates regret second_gap",
    "quality": "stage task budget method n mean_return regret best_hits fixed_return evaluated menu best_in_menu menu_regret affordable",
    "cost": "stage task budget method decisions transitions predictions padding mean_depth decision_ns steps_per_s active_steps_per_s decisions_per_s",
    "diagnostics": "stage task units uniform_loss uniform_draw uniform_contains heuristic_loss heuristic_draw heuristic_contains ordinary_mae distorted_mae",
    "particles": "stage task budget method groups particles paths path_fraction ess_per_group ess_fraction merged_ess_per_group final_ids parent_draws",
    "primary": "budget family method control blocks gain se lower upper worst_task worst_model severe_excess worst_loss_rate enough_room advance",
    "stress": "budget family method control task informed distorted faulty n change hits_delta fixed_change severe_up severe_down",
    "contrast": "budget label method control group units decisions change se fixed_change changes better worse severe_up severe_down affected worst best",
    "runs": "stage first stop system arch python cpu_ns worker_ns elapsed_ns rss_kib worker_kib",
}


def table(columns, rows):
    def field(x):
        return f"{x:.10f}" if isinstance(x, float) else str(x)

    lines = [columns.split(), *rows]
    require(all(len(row) == len(lines[0]) for row in lines), "wrong column count")
    return "".join("\t".join(map(field, row)) + "\n" for row in lines).encode()


def by_budget(cases, budget):
    return [u for u in cases if u.budget == budget]


def pick(cases):
    chosen = {}
    data = []
    for b in BUDGETS:
        rows = by_budget(cases, b)
        families = {**TREES, **challengers(b), "Fixed": FIXED}
        for label, menu in families.items():
            scores = {m: sum(u.loss(m) for u in rows) for m in menu}
            a, r, *_ = sorted(menu, key=scores.get)
            chosen[b, label] = a
            denom = len(rows) * SCALE
            data.append(
                (
                    b,
                    label,
                    a,
                    len(menu),
                    scores[a] / denom,
                    (scores[r] - scores[a]) / denom,
                )
            )
    return chosen, data


@cache
def critical(n):
    """Invert the symmetric Student probability for the seven pooled intervals."""
    v = n - 1
    norm = exp(lgamma((v + 1) / 2) - lgamma(v / 2)) / sqrt(pi * v)
    lo, hi = 0.0, 20.0
    for _ in range(52):
        mid = (lo + hi) / 2
        h = mid / 2048

        def height(i, h=h):
            return (1 + (i * h) ** 2 / v) ** (-(v + 1) / 2)

        area = (
            h
            * norm
            * (
                1
                + height(2048)
                + sum((4 if i % 2 else 2) * height(i) for i in range(1, 2048))
            )
            / 3
        )
        if area < 0.5 - 0.05 / 14:
            lo = mid
        else:
            hi = mid
    return hi


def gains(rows, x, y):
    return [u.loss(y) - u.loss(x) for u in rows]


def compare(rows, x, y):
    changes = gains(rows, x, y)
    blocks = defaultdict(list)
    losses = set()
    for u, d in zip(rows, changes, strict=True):
        blocks[u.index].append(d)
        if d <= -26:
            losses.add((u.task, u.index))
    require(len({len(b) for b in blocks.values()}) == 1, "incomplete block")
    values = [fmean(b) / SCALE for b in blocks.values()]
    return (
        len(values),
        len(rows),
        fmean(values),
        stdev(values) / sqrt(len(values)),
        fmean(u.return_of(x, True) - u.return_of(y, True) for u in rows) / SCALE,
        sum(u.plays[x].action != u.plays[y].action for u in rows),
        sum(d > 0 for d in changes),
        sum(d < 0 for d in changes),
        sum(d >= 26 for d in changes),
        sum(d <= -26 for d in changes),
        len(losses),
        min(changes) / SCALE,
        max(changes) / SCALE,
    )


def strata(rows):
    yield "all", rows
    for t in TASKS:
        yield t, [u for u in rows if u.task == t]
    for i, f in enumerate(("prior", "leaf", "model")):
        for flag in (0, 1):
            yield f + str(flag), [u for u in rows if u.flags[i] == flag]


def primary(rows, x, y):
    parts = dict(strata(rows))
    n, _, gain, se, *_ = compare(rows, x, y)
    radius = se * critical(n)
    scores = {k: gains(data, x, y) for k, data in parts.items()}
    worst_task = min(fmean(scores[t]) for t in TASKS) / SCALE
    worst_model = min(fmean(scores[m]) for m in ("model0", "model1")) / SCALE
    net = sum((d <= -26) - (d >= 26) for d in scores["all"]) / len(rows)
    harm = max(sum(d <= -26 for d in scores[t]) / len(scores[t]) for t in TASKS)
    enough = sum(u.loss(y) for u in rows) * 200 >= SCALE * len(rows)
    advance = (
        enough
        and gain >= 0.005
        and gain > se
        and min(worst_task, worst_model) >= -0.01
        and net <= 0.01
        and harm <= 0.05
    )
    return (
        n,
        gain,
        se,
        gain - radius,
        gain + radius,
        worst_task,
        worst_model,
        net,
        harm,
        int(enough),
        int(advance),
    )


def inventory(rows, m):
    decisions = [u.plays[m] for u in rows]
    size = len(rows)
    values = [u.return_of(m) for u in rows]
    losses = [u.loss(m) for u in rows]
    covered = []
    for u, p in zip(rows, decisions, strict=True):
        if p.menu:
            covered.append(
                max(u.q) - max(v for a, v in enumerate(u.q) if p.menu >> a & 1)
            )
    quality = (
        size,
        fmean(values) / SCALE,
        fmean(losses) / SCALE,
        losses.count(0),
        fmean(u.return_of(m, True) for u in rows) / SCALE,
        fmean(p.seen.bit_count() for p in decisions),
        fmean(p.menu.bit_count() for p in decisions),
        covered.count(0) if covered else "-",
        fmean(covered) / SCALE if covered else "-",
        sum(p.steps <= u.budget for p, u in zip(decisions, rows, strict=True)),
    )
    steps = sum(p.steps for p in decisions)
    preds = sum(p.predictions for p in decisions)
    padded = sum(p.padding for p in decisions)
    ns = sum(p.ns for p in decisions)
    cost = (
        size,
        steps,
        preds,
        padded,
        fmean(p.depth for p in decisions),
        ns,
        1e9 * steps / ns,
        1e9 * (steps - padded) / ns,
        1e9 * size / ns,
    )
    extra = None
    count = sum(p.particles for p in decisions)
    if count:
        paths = sum(p.distinct for p in decisions)
        bat = sum(p.batches for p in decisions)
        ess = sum(p.ess for p in decisions)
        merged = sum(p.combined for p in decisions)
        extra = (
            bat,
            count,
            paths,
            paths / count,
            ess / bat,
            ess / count,
            merged / bat if merged else "-",
            "-" if merged else fmean(p.retained for p in decisions),
            sum(p.parents for p in decisions),
        )
    return quality, cost, extra


def stress(rows, x, y):
    change = gains(rows, x, y)
    return (
        len(rows),
        fmean(change) / SCALE,
        sum((u.loss(x) == 0) - (u.loss(y) == 0) for u in rows),
        fmean(u.return_of(x, True) - u.return_of(y, True) for u in rows) / SCALE,
        sum(d >= 26 for d in change),
        sum(d <= -26 for d in change),
    )


def contrasts(out, valid, chosen):
    for b in BUDGETS:
        rows = by_budget(valid, b)
        control = chosen[b, "Fixed"]
        for label in challengers(b):
            x = chosen[b, label]
            key = (b, label, x, control)
            out["primary"].append((*key, *primary(rows, x, control)))
            for name, group in strata(rows):
                out["contrast"].append((*key, name, *compare(group, x, control)))
            for t, flags in product(TASKS, CASES):
                group = [u for u in rows if u.task == t and u.flags == flags]
                out["stress"].append((*key, t, *flags, *stress(group, x, control)))
            for ref in ("T16", "W16", "M16", "Direct", "Solve", "Flat"):
                out["contrast"].append(
                    (b, label, x, ref, "reference", *compare(rows, x, ref))
                )
        other = [("W16", "T16"), ("M16", "T16"), ("A10", "Aoff"), ("A10", "Inner")]
        if b == 390:
            other.extend([("B10", "Boff"), ("B10", "InnerB"), ("B10", "A10")])
        for x, y in other:
            for name, group in list(strata(rows))[:3]:
                out["contrast"].append(
                    (b, "diagnostic", x, y, name, *compare(group, x, y))
                )


def export(panels, headers):
    picked, choices = pick(panels["development"][0])
    out = {k: [] for k in HEADERS}
    out["choices"] = choices
    for stage, (data, forecast, _) in panels.items():
        for t in TASKS:
            values = forecast[t]
            out["diagnostics"].append(
                (stage, t, len(values), *map(fmean, zip(*values, strict=True)))
            )
            for b in BUDGETS:
                group = [u for u in data if u.task == t and u.budget == b]
                for m in (*WORKER, *python_methods(b)):
                    key = (stage, t, b, m)
                    quality, cost, extra = inventory(group, m)
                    out["quality"].append((*key, *quality))
                    out["cost"].append((*key, *cost))
                    if extra:
                        out["particles"].append((*key, *extra))
    if "validation" in panels:
        contrasts(out, panels["validation"][0], picked)
    for run in headers:
        out["runs"].append(tuple(run[x] for x in HEADERS["runs"].split()))
    return {name + ".tsv": table(HEADERS[name], rows) for name, rows in out.items()}
