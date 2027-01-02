"""Bound paired costs without conflating a speed test and an equivalence test."""

import hashlib
from math import comb
from statistics import median

from audit import MODES, SIZES
from scope import BLOCKS, CPUS, PANELS, TASKS, check

FAMILY = 60
SERVICE = (
    ("Shared1", "Mask1", 100),
    ("Shared1", "All1", 100),
    ("Shared32", "All32", 100),
    ("Shared1", "Literal1", 115),
    ("Shared32", "Literal32", 115),
    ("Shared1", "Endpoint1", 100),
    ("Shared32", "Endpoint32", 100),
    ("All1", "Ordinary1", 100),
)


def tsv(header, rows):
    def text(x):
        return f"{x:.10g}" if isinstance(x, float) else str(x)

    lines = [header.split(), *rows]
    check(all(len(row) == len(lines[0]) for row in lines), "table width")
    return "".join("\t".join(map(text, row)) + "\n" for row in lines)


def adjusted(wins):
    tail = sum(comb(BLOCKS, k) for k in range(wins, BLOCKS + 1))
    return min(1.0, FAMILY * tail / (2**BLOCKS))


def comparison(panel, scope, new, old, limit, pairs):
    check(len(pairs) == BLOCKS, "wrong number of experimental units")
    ratios = [a / b for a, b in pairs]
    ordered = sorted(ratios)
    wins = sum(100 * a < limit * b for a, b in pairs)
    p = adjusted(wins)
    total = sum(a for a, _ in pairs) / sum(b for _, b in pairs)
    return [
        panel,
        scope,
        new,
        old,
        limit / 100,
        wins,
        p,
        int(p <= 0.05),
        median(ratios),
        ordered[3],
        ordered[-4],
        total,
        max(ratios),
        ratios.index(max(ratios)),
    ]


def comparisons(indices, jobs):
    rows = []
    for panel in PANELS[1:]:
        for cpu in CPUS:
            for name in SIZES:
                limit = 90 if name in ("Short", "Menu", "Large") else 110
                old_new = [indices[cpu][panel, i, name] for i in range(BLOCKS)]
                rows.append(
                    comparison(
                        panel,
                        cpu,
                        name,
                        "Previous",
                        limit,
                        [(b, a) for a, b in old_new],
                    )
                )
        for task in TASKS:
            costs = [jobs[panel, i, task].costs for i in range(BLOCKS)]
            for new, old, limit in SERVICE:
                pairs = [(c[new].ns, c[old].ns) for c in costs]
                rows.append(comparison(panel, task, new, old, limit, pairs))
    check(len(rows) == FAMILY, "changed comparison family")
    return tsv(
        "panel scope candidate reference limit wins adjusted pass median low high pooled worst block",
        rows,
    )


def indexes(indices):
    rows = []
    for panel in PANELS:
        n = 1 if panel == "validation" else BLOCKS
        for cpu in CPUS:
            for name, size in SIZES.items():
                before, after = zip(*(indices[cpu][panel, i, name] for i in range(n)))
                length = 8192 if name == "Replay" else 16384
                unit = 4 * length * n
                rows.append(
                    [
                        panel,
                        cpu,
                        name,
                        size,
                        n,
                        length,
                        sum(before) / unit,
                        sum(after) / unit,
                        sum(after) / sum(before),
                    ]
                )
    return tsv("panel cpu case size blocks operations old_ns new_ns ratio", rows)


def decisions(jobs):
    rows = []
    bounds = []
    for panel in PANELS:
        blocks = 1 if panel == "validation" else BLOCKS
        for task in TASKS:
            series = [jobs[panel, i, task] for i in range(blocks)]
            n = sum(j.n for j in series)
            requests = 4 * n
            full = sum(j.full for j in series) / n
            distinct = sum(j.distinct for j in series) / n
            groups = sum(j.groups for j in series) / n
            bounds.append(
                [panel, task, blocks, n, full, distinct, groups, distinct / full]
            )
            for mode, batch in MODES:
                name = f"{mode}{batch}"
                values = [j.costs[name] for j in series]
                seconds = sum(c.ns for c in values) / 4e9
                latency = [
                    c.ns / (4 * 4 * j.n * 1000)
                    for j, c in zip(series, values, strict=True)
                ]
                worst = max(latency)
                rows.append(
                    [
                        panel,
                        task,
                        name,
                        requests,
                        seconds * 1e6 / requests,
                        requests / seconds,
                        median(latency),
                        worst,
                        latency.index(worst),
                        sum(c.paid for c in values) / requests,
                        sum(c.waves for c in values),
                        sum(c.initial for c in values),
                        sum(c.roots for c in values),
                        sum(c.recurrent for c in values),
                        sum(c.calls for c in values),
                        sum(c.residual for c in values) / (4 * requests),
                    ]
                )
    return {
        "service": tsv(
            "panel task mode requests us_per_request requests_per_s median_us worst_us block paid_per_request waves initial_batches initial_rows recurrent_batches recurrent_rows centered_score",
            rows,
        ),
        "bounds": tsv(
            "panel task blocks roots actions expected_distinct groups_of_eight paid_fraction",
            bounds,
        ),
    }


def tables(indices, jobs, collection, data):
    rows = []
    for cpu in CPUS:
        binary = collection[cpu]["binaries"]["tester"]
        rows.append(
            [
                cpu,
                binary,
                len(data.splitlines()),
                len(data),
                hashlib.sha256(data).hexdigest(),
            ]
        )
    return {
        "portable": tsv("cpu binary_sha256 menus bytes output_sha256", rows),
        "index": indexes(indices),
        **decisions(jobs),
        "comparisons": comparisons(indices, jobs),
    }
