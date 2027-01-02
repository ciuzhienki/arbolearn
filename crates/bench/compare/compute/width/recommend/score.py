"""Screen one development winner without using any validation result to choose it."""

import math
from collections import Counter, defaultdict
from statistics import fmean, median, stdev

from trial import CELLS, PANELS, READERS, TASKS, require, table

CANDIDATES = READERS[2:]
LIMITS = {"game": 1.5, "stock": 0.05, "lake8": 0.02, "dispatch": 0.05}


def severe(task, delta):
    return delta < -LIMITS[task]


def ratio(delta, span, pools):
    n = sum(span)
    require(n > 0, "zero opportunity")
    value = math.fsum(delta) / n
    residual = Counter()
    for x, d, p in zip(delta, span, pools, strict=True):
        residual[p] += x - value * d
    c = len(residual)
    radius = 1.96 * stdev(residual.values()) * math.sqrt(c) / n
    return value, value - radius, value + radius


def timing(times):
    return fmean(times), median(times), sorted(times)[math.ceil(0.95 * len(times)) - 1]


def direct(x, p, b):
    if x.task == "game":
        return x.simple[p, 0], x.simple[p, b]
    return x.simple["Mean"], x.simple["Step"]


def trial(x, cell):
    p, b = cell
    t = x.trees[p, b, "T16"]
    q = x.trees[p, b, "Q32"].reads[0]
    zero, other = direct(x, p, b)
    return t, (*t.reads, q, zero, other)


def methods(task):
    return (*READERS, "Q32", *(("Z", "F") if task == "game" else ("Mean", "Step")))


def cell_metrics(xs, task, cell):
    reads = [trial(x, cell) for x in xs]
    span = sum(max(x.truth.values()) - min(x.truth.values()) for x in xs)
    t = [tree for tree, _ in reads]
    base = [m[0] for _, m in reads]
    native = sum(y.ns for y in base)
    sums = []
    for i, name in enumerate(methods(task)):
        picks = [m[i] for _, m in reads]
        returns = [x.truth[y.action] for x, y in zip(xs, picks, strict=True)]
        delta = [
            value - x.truth[ref.action]
            for value, x, ref in zip(returns, xs, base, strict=True)
        ]
        total = sum(y.ns for y in picks)
        sums.append(
            (
                name,
                len(xs),
                fmean(returns),
                math.fsum(delta) / span,
                sum(y.action != z.action for y, z in zip(picks, base, strict=True)),
                sum(abs(v) > 1e-9 for v in delta),
                sum(severe(task, v) for v in delta),
                sum(y.tied for y in picks),
                sum(tree.guard for tree in t),
                sum(tree.biggest > 1 for tree in t),
                total / native,
                total,
                *timing([y.read for y in picks]),
                fmean(y.ns for y in picks),
                sum(y.near for y in picks),
            )
        )
    for row in sums:
        dominated = any(x[2] > row[2] and x[11] <= row[11] for x in sums[-2:])
        yield (*row, dominated)


def task_metrics(xs, name):
    task = xs[0].task
    i = READERS.index(name)
    pools = []
    span = []
    gain = []
    cross = []
    free = []
    harm = set()
    cases = []
    count = Counter()
    for x in xs:
        d = max(x.truth.values()) - min(x.truth.values())
        for p, b in CELLS:
            tree = x.trees[p, b, "T16"]
            reader = tree.reads[i]
            ref = tree.reads[0]
            a, y = reader.action, ref.action
            change = x.truth[a] - x.truth[y]
            pools.append(x.pool)
            span.append(d)
            gain.append(change)
            cross.append(x.truth[a] - x.truth[x.trees[p, b, "Q32"].reads[0].action])
            if not tree.guard:
                free.append(d)
            if severe(task, change):
                harm.add(x.pool)
            count.update(
                moves=int(a != y),
                results=int(abs(change) > 1e-9),
                losses=int(change < -1e-9),
                severe=int(severe(task, change)),
                reverse=int(severe(task, -change)),
                ties=int(reader.tied),
                kept_ties=int(reader.tied and a == y),
                guards=tree.guard,
                ns=reader.ns,
            )
            cases.append((change, x.pool, x.slot, p, b, a, y, x.truth[a], x.truth[y]))
    r, lo, hi = ratio(gain, span, pools)
    against = math.fsum(cross) / sum(span)
    safe = (
        count["severe"] * 100 < len(gain)
        and count["severe"] * 20 < count["results"]
        and count["results"] >= 20
    )
    stats = (
        name,
        len(xs),
        len(set(pools)),
        len(gain),
        fmean(gain),
        r,
        lo,
        hi,
        against,
        count["moves"],
        count["results"],
        count["losses"],
        count["severe"],
        count["reverse"],
        len(harm),
        count["guards"],
        count["ties"],
        count["kept_ties"],
        math.fsum(gain) / sum(free) if sum(free) else "-",
        count["ns"],
        safe,
    )
    return stats, min(cases)


def fixed_trees(xs):
    # Match comparisons within each additional search. These cannot win selection.
    out = defaultdict(list)
    for x in xs:
        for (p, b, name), tree in x.trees.items():
            if name != "T16":
                out[p, b, name].append((x, tree))
    for (p, b, name), rows in sorted(out.items()):
        for i, m in enumerate(READERS):
            changes = [
                x.truth[t.reads[i].action] - x.truth[t.reads[0].action] for x, t in rows
            ]
            yield (
                p,
                b,
                name,
                m,
                len(rows),
                fmean(changes),
                sum(d < -1e-9 for d in changes),
                sum(severe(xs[0].task, d) for d in changes),
                fmean(t.reads[i].ns for _, t in rows),
            )


def assess(data):
    cells = []
    tasks = []
    worst = []
    extras = []
    times = Counter()
    scores = {}
    for task in TASKS:
        xs = [x for x in data if x.task == task]
        for cell in CELLS:
            for row in cell_metrics(xs, task, cell):
                cells.append((task, *cell, *row))
                times[task, cell[1], row[0]] += row[11]
        for name in READERS:
            stat, case = task_metrics(xs, name)
            tasks.append((task, *stat))
            worst.append((task, name, *case))
        extras.extend((task, *row) for row in fixed_trees(xs))
    for name in CANDIDATES:
        stats = [row[1:] for row in tasks if row[1] == name]
        gains = [r[5] for r in stats]
        cross = [r[8] for r in stats]
        cell_floor = min(x[6] for x in cells if x[3] == name)
        ratios = [
            times[t, b, name] / times[t, b, "Native"] for t in TASKS for b in (32, 128)
        ]
        main = fmean(gains)
        tests = (
            main >= 0.001,
            gains[0] > 0 and sum(x > 0 for x in gains) >= 2,
            min(gains) >= -0.005,
            fmean(cross) > 0,
            min(cross) >= -0.005,
            cell_floor >= -0.01,
            max(ratios) <= 1.05,
            all(r[-1] for r in stats),
        )
        scores[name] = (
            main,
            fmean(cross),
            sum(r[-2] for r in stats),
            min(gains),
            min(cross),
            cell_floor,
            max(ratios),
            *tests,
            all(tests),
        )
    return scores, (tasks, cells, worst, extras)


def select(scores):
    return min(scores, key=lambda name: (-scores[name][0], scores[name][2], name))


def output(results, winner):
    screen = []
    stats = [[] for _ in range(4)]
    for p in PANELS:
        chosen, rows = results[p]
        screen.extend((p, name, name == winner, *chosen[name]) for name in CANDIDATES)
        for dest, src in zip(stats, rows, strict=True):
            dest.extend((p, *r) for r in src)
    return {
        "screen.tsv": table(
            "panel reader selected gain vs_Q32 ns minimum Q32_floor cell_floor slowest "
            "score breadth stable cross cross_stable cells time harm passes",
            screen,
        ),
        "tasks.tsv": table(
            "panel task reader roots units n delta ratio lo95 hi95 vs_Q32 moves changes down "
            "severe reverse harmed_units guard ties ties_native unguarded ns safe",
            stats[0],
        ),
        "matrix.tsv": table(
            "panel task prior budget method n mean ratio moves changes severe ties tree_guard "
            "tied_leaders time_ratio ns read_mean read_median read_p95 total_mean near direct_better",
            stats[1],
        ),
        "worst.tsv": table(
            "panel task reader delta unit slot prior budget action native payoff native_payoff",
            stats[2],
        ),
        "extra.tsv": table(
            "panel task prior budget search reader n gain down severe ns", stats[3]
        ),
    }
