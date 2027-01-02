"""Seven paired comparisons per panel. Keep latency and error claims separate."""

import math
import random
import statistics as st

from frozen import BLOCKS, LIVE, NAMES, RATES, READOUT, REPEATS, check
from witnesses import check_group

FAMILY = 14
PAIRS = (("Budget", "Signed", 0.85), ("Joint", "Two", 1.15))
EXTRA = (
    ("Record", "Teacher", 1.35),
    ("Record", "Full", 0.95),
    ("Record", "Original", 1.15),
)


def tsv(fields, rows):
    def fmt(x):
        if not isinstance(x, float):
            return str(x)
        check(math.isfinite(x), "nonfinite statistic")
        return f"{x:.12g}"

    return (
        "\n".join(
            [fields.replace(" ", "\t"), *("\t".join(map(fmt, row)) for row in rows)]
        )
        + "\n"
    )


def signs(wins):
    tail = sum(math.comb(BLOCKS, i) for i in range(wins, BLOCKS + 1))
    return min(1.0, FAMILY * tail / (1 << BLOCKS))


def comparison(jobs, num, den, limit):
    def sample(j, label):
        return j.targets[label].mse if num == "Budget" else j.clocks[label]

    x = [sample(j, num) for j in jobs]
    y = [sample(j, den) for j in jobs]
    ratios = [a / b for a, b in zip(x, y, strict=True)]
    wins = sum(r < limit for r in ratios)
    p = signs(wins)
    ranks = sorted(ratios)
    return (
        num,
        den,
        limit,
        wins,
        p,
        int(p <= 0.05),
        st.median(ratios),
        ranks[4],
        ranks[19],
        math.fsum(x) / math.fsum(y),
        max(ratios),
        ratios.index(max(ratios)),
    )


def resample(rows):
    # Descriptive paired intervals. All columns use exactly the same block draws.
    rng = random.Random(20261231)
    boot = [rng.choices(range(BLOCKS), k=BLOCKS) for _ in range(8192)]
    for label, values in rows:
        draws = sorted(st.fmean(values[i] for i in sample) for sample in boot)
        yield label, st.fmean(values), draws[204], draws[7987], min(values), max(values)


def intervals(jobs, rates):
    d = []
    for name in ("Fill", "Signed", "Budget"):
        d.append((f"{name}_bias2", [j.targets[name].bias2 for j in jobs]))
    for ref in ("Signed", "Fill"):
        for term in ("mse", "merged"):
            d.append(
                (
                    f"Budget_minus_{ref}_{term}",
                    [
                        getattr(j.targets["Budget"], term)
                        - getattr(j.targets[ref], term)
                        for j in jobs
                    ],
                )
            )
        d.append(
            (
                f"Budget_minus_{ref}_gain",
                [
                    j.targets["Budget"].gains[rates["Budget"]][0]
                    - j.targets[ref].gains[rates[ref]][0]
                    for j in jobs
                ],
            )
        )
    return resample(d)


def target(jobs, name):
    group = [j.targets[name] for j in jobs]

    def mean(attr):
        return st.fmean(getattr(x, attr) for x in group)

    worst = max(range(len(group)), key=lambda i: group[i].worst)
    peak = group[worst]
    root, rep = divmod(peak.case, REPEATS)
    return (
        name,
        mean("mse"),
        mean("merged"),
        mean("bias2"),
        peak.worst,
        worst,
        root,
        rep,
        sum(x.signed for x in group),
        max(x.debt for x in group),
        min(x.smallest for x in group),
        max(x.largest for x in group),
    )


def step(jobs, name, index, chosen):
    gains = [j.targets[name].gains[index] for j in jobs]
    worst = min(range(len(jobs)), key=lambda i: gains[i][2])
    return (
        name,
        RATES[index],
        int(index == chosen),
        st.fmean(x[0] for x in gains),
        sum(x[1] for x in gains),
        gains[worst][2],
        worst,
    )


def timers(jobs, mode):
    n = sum(j.calls for j in jobs)
    times = [j.clocks[mode] / (2 * j.calls) for j in jobs]
    initial = (
        sum(j.roots for j in jobs) if mode == "Cache" else n if mode in LIVE else 0
    )
    rows = sum(
        {
            "Record": j.paid,
            "Teacher": j.paid,
            "Original": j.original,
            "Full": REPEATS * j.slots,
            "Cache": j.slots,
        }.get(mode, 0)
        for j in jobs
    )
    return (
        mode,
        initial,
        rows,
        rows / n,
        st.fmean(times),
        st.median(times),
        max(times),
        times.index(max(times)),
    )


def costs(jobs):
    n = sum(j.calls for j in jobs)
    roots = sum(j.roots for j in jobs)
    slots = sum(j.slots for j in jobs)
    peak = max(jobs, key=lambda j: j.max_error)
    return (
        n,
        roots,
        slots,
        sum(j.paid for j in jobs) / n,
        sum(j.union for j in jobs) / slots,
        sum(j.endpoints for j in jobs) / n,
        sum(j.tickets for j in jobs) / n,
        max(j.max_paid for j in jobs),
        max(j.max_positions for j in jobs),
        max(j.max_list for j in jobs),
        st.fmean(j.value_mse for j in jobs),
        peak.max_error,
        peak.block,
        peak.error_case,
    )


HEADERS = {
    "comparisons": "numerator denominator limit wins adjusted_p pass median lower upper pooled worst block",
    "intervals": "quantity mean lower upper min_block max_block",
    "labels": "target mse mse16 bias2 max_error2 block root repeat signed_packets max_debt smallest largest",
    "steps": "target step selected mean_gain regressions min_gain block",
    "timing": "method initial_rows successor_rows successors_per_request mean_ns median_ns worst_ns block",
    "charges": "packets roots slots mean_queries union_share mean_endpoints mean_tickets max_queries max_endpoints longest_list scalar_mse worst_abs block packet",
    "floor": "menus signed_gap budget_gap upper_num upper_den expected_rows nonnegative_e15 budget_mse signed_mse",
}


def tables(groups):
    data = {k: [] for k in HEADERS}
    selected = {}
    for (panel, task), jobs in groups.items():
        key = (panel, task)
        n, old, new, budget, lower = check_group(jobs)
        data["floor"].append(
            (
                *key,
                n,
                old,
                new,
                budget.numerator,
                budget.denominator,
                float(budget),
                lower,
                st.fmean(j.targets["Budget"].mse for j in jobs),
                st.fmean(j.targets["Signed"].mse for j in jobs),
            )
        )
        data["charges"].append((*key, *costs(jobs)))
        for name in NAMES:
            data["labels"].append((*key, *target(jobs, name)))
        if panel == "validation":
            selected[task] = {
                name: max(
                    range(len(RATES)), key=lambda i: jobs[0].targets[name].gains[i][0]
                )
                for name in NAMES
            }
        for name in NAMES:
            chosen = selected[task][name]
            for index in range(len(RATES)):
                data["steps"].append((*key, *step(jobs, name, index, chosen)))
        online = task == "stations"
        for mode in READOUT + (LIVE if online else ()):
            data["timing"].append((*key, *timers(jobs, mode)))
        if panel == "validation":
            continue
        check(len(jobs) == BLOCKS, "incomplete panel")
        for test in PAIRS + (EXTRA if online else ()):
            data["comparisons"].append((*key, *comparison(jobs, *test)))
        for row in intervals(jobs, selected[task]):
            data["intervals"].append((*key, *row))
    check(len(data["comparisons"]) == FAMILY, "wrong number of comparisons")
    return {
        f"{name}.tsv": tsv("panel task " + HEADERS[name], rows)
        for name, rows in data.items()
    }
