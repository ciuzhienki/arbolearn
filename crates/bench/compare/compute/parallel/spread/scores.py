"""Paired estimates. One statistical observation is a full randomized block."""

from fractions import Fraction
from math import comb, prod
from statistics import median

from slate import CASES, GUARDS, PATHS, PRIMARY, ROUNDS, require

FIXED = (64, 32, 8, 4)
COLUMNS = "panel task group limit wins p holm min low median high max duplicate guard fixed overall"


def show(x):
    return f"{x:.10g}" if isinstance(x, float) else str(x)


def table(header, rows):
    width = len(header.split())
    lines = [header.replace(" ", "\t")]
    for row in rows:
        require(len(row) == width, f"bad width {row}")
        lines.append("\t".join(map(show, row)))
    return "\n".join(lines) + "\n"


def times(block, task, arm):
    return sum(s.ns for s in block[task][arm])


def cells(task, cases=CASES):
    return [c for c in cases if c != "Short" or task in ("play", "fresh")]


def ratio(data, index, case, task, arm=0, against=64):
    sample = data[f"{index:02d}-{case}"]
    return Fraction(times(sample, task, arm), times(sample, task, against))


def means(data, task, names, arm=0, against=64):
    """Exact products for all decisions and geometric ratios for reporting."""
    cases = cells(task, names)
    products = [
        prod(ratio(data, i, c, task, arm, against) for c in cases)
        for i in range(ROUNDS)
    ]
    return products, [float(v) ** (1 / len(cases)) for v in products]


def select(validation, task):
    cases = cells(task)
    total = {
        a: prod(ratio(validation, i, name, task, a) for i in range(3) for name in cases)
        for a in FIXED
    }
    return min(FIXED, key=total.get), [
        float(total[a]) ** (1 / (3 * len(cases))) for a in FIXED
    ]


def validation_table(data):
    selected = {}
    rows = []
    for task in PATHS:
        arm, rates = select(data, task)
        selected[task] = arm
        rows.append([task, arm, *rates])
    return selected, table("task fixed original width32 width8 width4", rows)


def upper(data, case, task):
    return sorted(ratio(data, i, case, task) for i in range(ROUNDS))[16]


def tail(wins):
    return Fraction(sum(comb(ROUNDS, i) for i in range(wins, ROUNDS + 1)), 2**ROUNDS)


def adjust(ps):
    indices = sorted(range(len(ps)), key=ps.__getitem__)
    result = [0] * len(ps)
    p = 0
    for j, i in enumerate(indices):
        p = min(1, max(p, (len(ps) - j) * ps[i]))
        result[i] = float(p)
    return result


def decision(panels, selected):
    rows = []
    tests = []
    for panel in ("a", "b"):
        data = panels[panel]
        for task in PATHS:
            fixed = selected[task]
            _, relative = means(data, task, CASES, 0, fixed)
            guard = max(upper(data, c, task) for c in cells(task, GUARDS))
            for name, group, limit in [
                ("main", PRIMARY, "0.90"),
                ("guard", GUARDS, "1.08"),
            ]:
                product, values = means(data, task, group)
                values.sort()
                _, control = means(data, task, group, 63)
                threshold = Fraction(limit) ** len(cells(task, group))
                wins = sum(v < threshold for v in product)
                tests.append(tail(wins))
                rows.append(
                    [
                        panel,
                        task,
                        name,
                        limit,
                        wins,
                        float(tests[-1]),
                        None,
                        values[0],
                        values[6],
                        median(values),
                        values[17],
                        values[-1],
                        median(control),
                        float(guard),
                        fixed,
                        median(relative),
                    ]
                )
    for row, value in zip(rows, adjust(tests), strict=True):
        row[6] = value
    return table(COLUMNS, rows), rows


def accepted(rows):
    require(len(rows) == 20, "incomplete decisions")
    return [
        task
        for task in PATHS
        if all(
            r[6] <= 0.05 and 0.95 <= r[12] <= 1 / 0.95 and r[13] < 1.10 and r[15] <= 1
            for r in rows
            if r[1] == task
        )
    ]


def workload(data, stage, task, case, selected):
    jobs = [data[f"{i:02d}-{case}"][task] for i in range(ROUNDS)]
    ns = {a: [sum(s.ns for s in j[a]) / 2 for j in jobs] for a in (*FIXED, 63, 0)}
    inputs = [j[64][0] for j in jobs]
    values = sorted(float(ratio(data, i, case, task)) for i in range(ROUNDS))
    base = ns[64]
    candidate = ns[0]
    n, a, b, precision, _ = CASES[case]
    transitions = sum(s.expansions for s in inputs)
    fixed = [
        median(t / baseline for t, baseline in zip(ns[arm], base, strict=True))
        for arm in FIXED[1:]
    ]
    best_cell = median(
        new / min(ns[arm][i] for arm in FIXED) for i, new in enumerate(candidate)
    )
    comparable = median(
        new / old for new, old in zip(candidate, ns[selected[task]], strict=True)
    )
    rows_s = n * ROUNDS * 1e9 / sum(candidate)
    opens_s = transitions * 1e9 / sum(candidate) if task in ("play", "fresh") else 0
    return [
        stage,
        case,
        task,
        n,
        a,
        b,
        precision,
        inputs[0].visits,
        median(s.expansions for s in inputs),
        max(s.retained for s in inputs),
        inputs[0].grid,
        jobs[0][0][0].grid,
        median(base) / 1000,
        median(candidate) / 1000,
        sorted(base)[22] / 1000,
        sorted(candidate)[22] / 1000,
        values[0],
        values[6],
        median(values),
        values[16],
        values[17],
        values[-1],
        sum(x > 1 for x in values),
        sum(x > 1.10 for x in values),
        median(ns[63][i] / base[i] for i in range(ROUNDS)),
        *fixed,
        comparable,
        best_cell,
        rows_s,
        opens_s,
    ]


def workloads(panels, selected):
    return table(
        "panel case task rows width budget type visits expanded max_tree_bytes"
        " blocks64 blocks0 old_us new_us old_p95_us new_p95_us"
        " min low median upper high worst slower above110 duplicate"
        " width32 width8 width4 selected oracle rows_s expanded_s",
        [
            workload(panels[s], s, t, c, selected)
            for s in ("a", "b")
            for t in PATHS
            for c in cells(t)
        ],
    )


def cold_table(data):
    rows = []
    for task in PATHS[:-1]:

        def get(i, a, task=task):
            return data[f"first{i}-{a}"][task][a]

        for i in range(4):
            for a in (64, 0):
                readings = get(i, a)
                old = get(i, 64)
                rows.append(
                    [
                        task,
                        i,
                        a,
                        *(r.ns / 1000 for r in readings),
                        readings[0].ns / old[0].ns,
                        median(r.ns for r in readings[1:])
                        / median(r.ns for r in old[1:]),
                    ]
                )
    return table(
        "task pair arm initial_us second_us third_us initial_ratio repeat_ratio", rows
    )
