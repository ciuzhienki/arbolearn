"""Price the shared work and classify both execution orders before unblinding."""

from fractions import Fraction as F
from itertools import pairwise
from statistics import median
from typing import NamedTuple

from decode import GRID, LIVE, ORDERS, PANELS, repetitions, require, sequence


def table(header, rows):
    def show(x):
        return format(float(x), ".10g") if isinstance(x, F) else str(x)

    columns = header.split()
    lines = ["\t".join(columns)]
    for row in rows:
        require(len(row) == len(columns), "table width")
        lines.append("\t".join(map(show, row)))
    return ("\n".join(lines) + "\n").encode()


class Clock(NamedTuple):
    first: int
    warm: int
    sham: F
    phases: tuple
    total: int
    first_release: int = 0
    warm_release: int = 0


def costs(panel, key):
    trial = panel.trials[key]
    pairs = repetitions(key)
    arms = sequence(trial.pattern, key).translate(str.maketrans("XY", panel.order))

    def measure(role):
        kept = [(i, row) for i, row in enumerate(trial.times) if arms[i] == role]
        body = [((i - 2) % 18, sum(t[:3]), t) for i, t in kept[1:]]
        warm = [t for i, _, t in body if i in (1, 2, 3, 4, 14, 15, 16, 17)]
        center = [n for i, n, _ in body if i in (6, 7, 11, 12)]
        edge = [n for i, n, _ in body if i in (5, 8, 10, 13)]
        require(
            (len(kept), len(warm), len(center), len(edge))
            == (1 + 18 * pairs, 8 * pairs, 4 * pairs, 4 * pairs),
            "clock balance",
        )
        phases = tuple(map(sum, zip(*warm, strict=True)))
        return Clock(
            sum(kept[0][1][:3]),
            sum(phases[:3]),
            F(sum(center), sum(edge)),
            phases[:3],
            sum(sum(t) for _, t in kept),
            kept[0][1][3],
            phases[3],
        )

    return measure("a"), measure("b")


def work(panel, key):
    name, budget = key
    if name == "teacher":
        groups = [*panel.waves] + ([panel.missing] if panel.missing else [])
    elif name == "lookup":
        groups = [LIVE]
    else:
        groups = [panel.roots[key]]
    size = 60 if name in ("teacher", "lookup") else 256
    count = runs = unique = physical = 0
    for states in groups:
        # Each measured call passed the original shape and block limits.
        # None use noise, variable budgets, or masks apart from mask.
        n = len(states)
        require(size > n // 2 and n > 0 and max(states) < size, "large table")
        low = len(set(states))
        used = low if name != "mask" and low <= n // 2 else n
        count += len(states)
        runs += 1 + sum(a != b for a, b in pairwise(states))
        unique += low
        physical += used
    return len(groups), count, runs, unique, physical, count * budget, physical * budget


def classify(samples, reduced, pairs=1):
    warm = [[F(b.warm, a.warm) for a, b in group] for group in samples]
    first = [[F(b.first, a.first) for a, b in group] for group in samples]
    shams = [[pair[i].sham for pair in group] for i in range(2) for group in samples]
    stable = all(
        F(95, 100) <= median(row) <= F(105, 100)
        and sum(F(4, 5) <= x <= F(5, 4) for x in row) >= 6
        for row in shams
    )
    center = tuple(map(median, warm))
    both = [max(row) for row in zip(*warm, strict=True)]
    wins = sum(x < 1 for x in both)
    losses = sum(min(row) > 1 for row in zip(*warm, strict=True))
    safe = max(center) <= F(105, 100) and sum(x <= F(115, 100) for x in both) >= 6
    product = median(x * y for x, y in zip(*first, strict=True))
    cold = product <= F(36, 25)
    speed = (
        max(center) <= F(9, 10)
        and wins >= 7
        and sum(x <= F(95, 100) for x in both) >= 6
    )
    slow = stable and min(center) > F(105, 100) and losses >= 6
    gain = reduced and speed and stable and safe and cold
    paired = list(zip(*samples, strict=True))
    summed = median(
        F(sum(b.first for a, b in row), sum(a.first for a, b in row)) for row in paired
    )

    def saving(attr, n):
        return median(
            F(sum(getattr(a, attr) - getattr(b, attr) for a, b in row), n)
            for row in paired
        )

    return (
        *center,
        *map(median, first),
        product,
        summed,
        saving("first", 2),
        saving("warm", 16 * pairs),
        max(both),
        wins,
        losses,
        int(stable),
        int(safe),
        int(cold),
        int(slow),
        int(speed),
        int(gain),
    )


def joint(ratios, teacher=False):
    """Require seven simultaneous wins and either a practical gain or parity beaten."""
    require(len(ratios) == 2 and all(len(r) == 8 for r in ratios), "ratio count")
    centers = tuple(map(median, ratios))
    wins = sum(max(row) < 1 for row in zip(*ratios, strict=True))
    enough = max(centers) <= F(9, 10) if teacher else max(centers) < 1
    return (*centers, wins, int(enough and wins >= 7))


def applications(panels, records):
    rows = []
    for release in (0, 1):

        def time(p, o, key, side, cold, release=release):
            c = records[p, o, key][side]
            if not cold:
                return c.warm + release * c.warm_release
            panel = panels[p, o]
            return (
                sum(panel.model)
                + panel.pack[key[0]][side]
                + c.first
                + release * c.first_release
            )

        for name, divisor, side, cold in (
            ("teacher_cold", GRID[0], 0, True),
            ("teacher_warm", GRID[0], 0, False),
            ("lookup_cold", GRID[1], 1, True),
            ("lookup_warm", GRID[1], 1, False),
        ):
            pairs = [
                [
                    F(time(p, o, GRID[0], 1, cold), time(p, o, divisor, side, cold))
                    for p in PANELS
                ]
                for o in ORDERS
            ]
            rows.append((name, release, *joint(pairs, name.startswith("teacher"))))
    return rows


def summary(panels):
    """A solves all requested roots. Price B independently from its returned visits."""
    require(set(panels) == {(p, o) for p in PANELS for o in ORDERS}, "incomplete trial")
    trials, results, costs_by_case, checks, details = [], [], [], [], []
    seen = set()
    totals = [0, 0]
    records = {}
    for p in PANELS:
        x, y = (panels[p, o] for o in ORDERS)
        require(
            (x.first, x.pattern, x.waves, x.labels, x.missing, x.roots)
            == (y.first, y.pattern, y.waves, y.labels, y.missing, y.roots),
            "paired trajectory",
        )
        lanes = set(range(x.first, x.first + 8))
        require(
            not seen & lanes and (p != "a" or x.first == 37),
            "seed overlap or source example",
        )
        seen |= lanes
        for key in GRID:
            t = x.trials[key]
            require(t[:3] == y.trials[key][:3], "report changed across orders")
            checks.append((p, *key, t.words, t.report))
            w = work(x, key)
            calls = 2 * (1 + 18 * repetitions(key))
            costs_by_case.append((p, *key, *w))
            for j in range(2):
                totals[j] += calls * w[-2 + j]
            for o in ORDERS:
                panel = panels[p, o]
                require(panel.order == o, "order mismatch")
                pair = costs(panel, key)
                records[p, o, key] = pair
                for side, clock in zip("ab", pair, strict=True):
                    trials.append(
                        (
                            p,
                            o,
                            *key,
                            side,
                            clock.first,
                            clock.warm,
                            *clock.phases,
                            clock.first_release,
                            clock.warm_release,
                            clock.sham,
                            clock.total,
                        )
                    )
        for o in ORDERS:
            panel = panels[p, o]
            for j, side in enumerate("ab"):
                t, u = (records[p, o, k][j] for k in GRID[:2])
                init = sum(panel.model)
                teacher = init + panel.pack["teacher"][j] + t.first
                lookup = init + panel.pack["lookup"][j] + u.first
                details.append(
                    (
                        p,
                        o,
                        side,
                        panel.first,
                        len(panel.missing),
                        *panel.model,
                        *(
                            panel.pack[k][j]
                            for k in ("teacher", "lookup", "wide", "narrow")
                        ),
                        teacher,
                        lookup,
                        F(teacher, lookup),
                        F(t.warm, u.warm),
                        F(teacher + t.first_release, lookup + u.first_release),
                        F(t.warm + t.warm_release, u.warm + u.warm_release),
                    )
                )
    for key in GRID:
        groups = [[records[p, o, key] for p in PANELS] for o in ORDERS]
        reduced = all(r[-1] < r[-2] for r in costs_by_case if r[1:3] == key)
        results.append(
            (*key, int(reduced), *classify(groups, reduced, repetitions(key)))
        )
    stats = [sum(r[i] for r in results) for i in (-6, -5, -4, -3, -1)]
    primary = results[0][-1]
    repeated = results[2][-1]
    passed = int(min(stats[:3]) == len(GRID) and primary and repeated)
    extra = applications(panels, records)
    gates = {name: ok for name, release, *_, ok in extra if release}
    uncached = passed * gates["teacher_cold"]
    example = uncached * gates["lookup_cold"] * gates["lookup_warm"]
    return {
        "checks.tsv": table("panel case budget words fingerprint", checks),
        "process.tsv": table(
            "panel order case budget role first_ns warm_ns warm_setup_ns warm_body_ns warm_finish_ns first_release_ns warm_release_ns sham all_ns",
            trials,
        ),
        "work.tsv": table(
            "panel case budget calls roots adjacent distinct solved_b visits_a visits_b",
            costs_by_case,
        ),
        "lake.tsv": table(
            "panel order role first_seed missing model_ns value_ns pack_teacher_ns pack_lookup_ns pack_wide_ns pack_narrow_ns cold_teacher_ns cold_lookup_ns cold_teacher_over_lookup warm_teacher_over_lookup cold_with_release_ratio warm_with_release_ratio",
            details,
        ),
        "cases.tsv": table(
            "case budget all_reduced ab ba first_ab first_ba first_product first_sum_ratio first_saved_ns warm_saved_ns worst joint_wins joint_losses stable safe first_ok slow speed qualified",
            results,
        ),
        "application.tsv": table(
            "comparison release ab ba joint_wins passed",
            extra,
        ),
        "decision.tsv": table(
            "cases stable safe first_ok slow qualified teacher repeated warm_eligible teacher_cold lookup_cold lookup_warm eligible example visits_a visits_b",
            [
                (
                    len(GRID),
                    *stats,
                    primary,
                    repeated,
                    passed,
                    gates["teacher_cold"],
                    gates["lookup_cold"],
                    gates["lookup_warm"],
                    uncached,
                    example,
                    *totals,
                )
            ],
        ),
    }
