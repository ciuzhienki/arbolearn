"""Paired inference. Cluster at each start and stratify by task."""

import math
from fractions import Fraction
from statistics import fmean, median, stdev, variance

from study import (
    BUDGETS,
    CASES,
    FAMILIES,
    FIXED,
    LIMITED,
    METHODS,
    SEVERE,
    TASKS,
    require,
    world,
)


def t_limit(df, intervals=12):
    """Two-sided Student quantile via the integral of cos(theta)^(df - 1)."""
    require(df > 0 and intervals > 0, "t degrees or multiplicity")

    def area(angle):
        c, s = math.cos(angle), math.sin(angle)
        k = df - 1
        v = s if k % 2 else angle
        for i in range(2 + k % 2, k + 1, 2):
            v = ((i - 1) * v + s * c ** (i - 1)) / i
        return v

    lo, hi = 0.0, math.pi / 2
    target = (1 - 0.05 / intervals) * area(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        if area(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan(hi)


def stratified(parts):
    return math.sqrt(sum(variance(x) / len(x) for x in parts)) / len(parts)


def interval(values, parts=None):
    avg = fmean(values)
    se = stdev(values) / math.sqrt(len(values)) if parts is None else stratified(parts)
    gap = t_limit(len(values) - 1) * se
    direction = "gain" if avg > gap else "harm" if avg < -gap else "unclear"
    return avg, se, avg - gap, avg + gap, direction


def table(rows):
    def field(x):
        return f"{x:.10f}" if isinstance(x, float) else str(x)

    return "".join("\t".join(map(field, row)) + "\n" for row in rows).encode("ascii")


def combine(parts):
    return [fmean(block) for block in zip(*parts, strict=True)]


def division(top, bottom):
    return top / bottom if bottom else "-"


def regret(u, name):
    span = max(u.labels.values()) - min(u.labels.values())
    return (
        Fraction(sum(u.loss(c, name) for c in CASES), len(CASES) * span)
        if span
        else Fraction()
    )


def select(group):
    costs = {m: sum(regret(u, m) for u in group) for m in METHODS}
    menus = {
        **FAMILIES,
        "fixed": FIXED,
        "greedy": ("M16", "M4"),
        "redraw": ("W16", "W4"),
    }
    return {family: min(names, key=costs.get) for family, names in menus.items()}


def cases(name):
    return tuple(c for c in CASES if name not in LIMITED or c[2] == 128)


def quantiles(values):
    seq = sorted(values)
    return tuple(seq[math.ceil(len(seq) * p / 10) - 1] for p in (1, 5, 9))


def matrix(group, name):
    scores = loss = best = admit = try_best = visits = rows = moves = ns = proof = (
        cut
    ) = unused = peak = 0
    chosen = cases(name)
    losses = []
    for u in group:
        optimum = max(u.labels.values())
        mask = sum(1 << a for a, q in u.labels.items() if q == optimum)
        subtotal = 0
        for c in chosen:
            x = u.plays[*c, name]
            scores += u.labels[x.action]
            subtotal += optimum - u.labels[x.action]
            best += u.labels[x.action] == optimum
            admit += bool(mask & x.admitted)
            try_best += bool(mask & x.tried)
            visits += x.visits
            peak += x.peak
            rows += x.rows
            moves += x.moves
            ns += x.ns
            proof += x.stop == "proof"
            cut += x.stop == "rows"
            if name != "Z":
                unused += c[2] - x.visits
        loss += subtotal
        losses.append(subtotal / len(chosen))
    n = len(chosen) * len(group)
    return (
        n,
        scores,
        scores / n,
        loss / n,
        *quantiles(losses),
        best,
        admit,
        try_best,
        visits,
        rows,
        0 if name == "Z" else rows,
        moves,
        ns,
        proof,
        cut,
        unused,
        peak,
    )


def contrast(group, left, right, cells):
    """Include ties and flat menus in every paired denominator."""
    deltas = []
    timings = []
    extrema = []
    up = down = gains = harms = changed = unequal = lift = lost = 0
    xrows = yrows = xsteps = ysteps = xtime = ytime = 0
    for u in group:
        high = max(u.labels.values())
        span = high - min(u.labels.values())
        threshold = SEVERE[u.unit.task]
        subtotal = 0
        for c in cells:
            x, y = u.plays[*c, left], u.plays[*c, right]
            a, b = u.labels[x.action], u.labels[y.action]
            d = a - b
            subtotal += d
            extrema.append((d, u.unit.index, *c, x.action, y.action, a, b))
            up += d > 0
            down += d < 0
            gains += d >= threshold
            harms += d <= -threshold
            changed += x.action != y.action
            lift += a == high and b < high
            lost += a < high and b == high
            unequal += x.rows != y.rows
            xrows += x.rows
            yrows += y.rows
            xsteps += x.moves
            ysteps += y.moves
            xtime += x.ns
            ytime += y.ns
            timings.append(x.ns / y.ns)
        deltas.append(subtotal / (span * len(cells)) if span else 0.0)
    low, high = min(extrema), max(extrema)
    work = (xrows / yrows, division(xsteps, ysteps), xtime / ytime)
    row = (
        left,
        right,
        len(deltas),
        len(timings),
        fmean(item[0] for item in extrema),
        fmean(deltas),
        stdev(deltas) / math.sqrt(len(deltas)),
        changed,
        up,
        down,
        lift,
        lost,
        low[0],
        high[0],
        gains,
        harms,
        unequal,
        *work,
        median(timings),
    )
    return deltas, row, (low, high), gains >= harms, work


def comparisons(picks):
    return {
        "primary": ("M16", "T16"),
        "redraw": ("M16", "W16"),
        "selected": (picks["greedy"], picks["fixed"]),
        "widths": (picks["greedy"], picks["tracking"]),
        "direct": ("M16", "Z"),
        "tuned": (picks["greedy"], picks["redraw"]),
        "meter": ("MC", "TC"),
        "repeat": ("A16", "T16"),
    }


def sheet(header):
    return [header.split()]


class Report:
    def __init__(self):
        fields = "method reference blocks count raw_gain gain se changed better worse fixed lost worst best severe_up severe_down unequal_rows rows_ratio moves_ratio ns_ratio median_ratio"
        self.tables = {
            "selected": sheet(
                "task family choice raw_loss instances normalized_regret"
            ),
            "solver": sheet(
                "stage task instances flat retries setup_ns solver_ns formatting_ns decisions decision_ns"
            ),
            "matrix": sheet(
                "stage task method count raw_sum raw_mean regret p10 p50 p90 hits admitted tried visits rows model_rows moves ns proofs row_stops unused peak"
            ),
            "pairs": sheet("stage task contrast " + fields),
            "slices": sheet("task scope " + fields),
            "examples": sheet(
                "task contrast extreme panel raw_difference unit prior leaf budget action base score base_score"
            ),
            "intervals": sheet("task contrast blocks gain se lower upper evidence"),
            "panels": sheet("stage contrast blocks gain se by_index_se"),
            "gates": sheet(
                "task lower_positive directions budgets risk selected capped forecasts cost_dominance follow_up"
            ),
        }
        self.effects = {}
        self.selected = {}
        self.costs = {}
        self.guard = {}
        self.slices = {}

    def choices(self, groups):
        for t, g in groups.items():
            picks = self.selected[t] = select(g)
            for key, winner in picks.items():
                loss = sum(u.loss(c, winner) for u in g for c in CASES)
                self.tables["selected"].append(
                    (t, key, winner, loss, len(g), fmean(regret(u, winner) for u in g))
                )
        return table(self.tables["selected"])

    def add(self, stage, groups):
        for t, g in groups.items():
            methods = (*METHODS, *LIMITED)
            rows = {m: matrix(g, m) for m in methods}
            for m in methods:
                self.tables["matrix"].append((stage, t, m, *rows[m]))
            if stage != "blind":
                self.tables["solver"].append(
                    (
                        stage,
                        t,
                        len(g),
                        sum(
                            min(x.labels.values()) == max(x.labels.values()) for x in g
                        ),
                        sum(x.unit.repeats for x in g),
                        sum(x.setup for x in g),
                        sum(x.solve for x in g),
                        sum(x.formatting for x in g),
                        sum(len(x.plays) for x in g),
                        sum(p.ns for x in g for p in x.plays.values()),
                    )
                )
            for name, (a, b) in comparisons(self.selected[t]).items():
                e, row, _, risk, work = contrast(g, a, b, cases(a))
                self.effects[stage, t, name] = e
                self.tables["pairs"].append((stage, t, name, *row))
                if stage == "blind" and name == "primary":
                    self.costs[t] = work
                    self.guard[t] = risk
            if stage == "blind":
                self.inspect(t, g)
        for name in comparisons(self.selected["G"]):
            parts = [self.effects[stage, t, name] for t in TASKS]
            e = combine(parts)
            self.effects[stage, "all", name] = e
            self.tables["panels"].append(
                (
                    stage,
                    name,
                    len(e),
                    fmean(e),
                    stratified(parts),
                    stdev(e) / math.sqrt(len(e)),
                )
            )

    def inspect(self, t, g):
        require([u.unit.index for u in g] == list(range(128)) * 2, "blind panel order")
        require(
            len({u.unit.salt for u in g[:128]})
            == len({u.unit.salt for u in g[128:]})
            == 1
            and g[0].unit.salt != g[-1].unit.salt,
            "blind panel identity",
        )
        self.slices[t] = {}
        for budget in BUDGETS:
            cells = tuple(c for c in CASES if c[2] == budget)
            self.slice(t, g, str(budget), cells)
        for p, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
            cells = tuple(c for c in CASES if c[:2] == (p, v))
            self.slice(t, g, f"p{p}v{v}", cells)
            if t == "R":
                for band, upper in (("low", False), ("high", True)):
                    part = [u for u in g if (world(u.unit.seed)[0] > 28) == upper]
                    require(len(part) > 1, "contract stratum")
                    self.slice(t, part, f"{band}_p{p}v{v}", cells)
        for name, (a, b) in comparisons(self.selected[t]).items():
            if name not in {"primary", "selected", "meter", "redraw"}:
                continue
            for panel, part in (("a", g[: len(g) // 2]), ("b", g[len(g) // 2 :])):
                extremes = contrast(part, a, b, cases(a))[2]
                for tag, item in zip(("low", "high"), extremes, strict=True):
                    self.tables["examples"].append((t, name, tag, panel, *item))

    def slice(self, t, g, tag, cells):
        values, row, *_ = contrast(g, "M16", "T16", cells)
        self.tables["slices"].append((t, tag, *row))
        self.slices[t][tag] = values

    def finish(self):
        effects = self.effects
        tests = {
            (t, "primary"): effects["blind", t, "primary"] for t in (*TASKS, "all")
        }
        for name in ("redraw", "selected", "meter"):
            tests["all", name] = effects["blind", "all", name]
        for tag, v in self.slices["R"].items():
            if tag.startswith("p"):
                tests["R", tag] = v
        require(len(tests) == 12, "interval family")
        bounds = {}
        for (task, name), values in tests.items():
            parts = (
                [effects["blind", t, name] for t in TASKS] if task == "all" else None
            )
            require(len(values) == 256, "blind interval size")
            row = interval(values, parts)
            bounds[task, name] = row[2]
            self.tables["intervals"].append((task, name, len(values), *row))
        for t in (*TASKS, "all"):
            general = t == "all"
            tasks = TASKS if general else (t,)
            stable = all(
                fmean(effects[s, t, "primary"]) > 0 for s in ("validation", "a", "b")
            )
            budgets = all(
                fmean(combine(self.slices[k][str(b)] for k in tasks)) >= 0
                for b in BUDGETS
            )
            if general:
                stable = stable and all(fmean(tests[k, "primary"]) >= 0 for k in tasks)
            forecast = t not in ("all", "R") or all(
                fmean(v) >= 0 for key, v in self.slices["R"].items() if "p" in key
            )

            def secondary(name, t=t, general=general):
                return (
                    bounds[t, name] > 0
                    if general
                    else fmean(effects["blind", t, name]) >= 0
                )

            cost = all(fmean(self.costs[k][i] for k in tasks) <= 1.0 for i in range(3))
            checks = (
                bounds[t, "primary"] > 0,
                stable,
                budgets,
                all(self.guard[k] for k in tasks),
                secondary("selected"),
                secondary("meter"),
                forecast,
            )
            self.tables["gates"].append(
                (t, *map(int, checks), int(cost), int(all(checks)))
            )

    def export(self):
        return {key + ".tsv": table(rows) for key, rows in self.tables.items()}
