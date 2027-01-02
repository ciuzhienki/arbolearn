"""Cut errors, scale crossovers, covariance, and cost accounting."""

from collections import defaultdict
from itertools import combinations
from statistics import fmean

import evidence
from panel import CASES, FACTORS, METHODS, SHORT, profile


def aggregate(output, stage, task, group):
    for m in METHODS + SHORT + (("F",) if task == "J" else ()):
        for p in (0, 1):
            cells = [c for c in CASES if c[0] == p and (m not in SHORT or c[2] == 128)]
            work = []
            for s in group:
                high = max(s.labels.values())
                span = max(1, high - min(s.labels.values()))
                winners = sum(1 << a for a, q in s.labels.items() if q == high)
                for c in cells:
                    result = s.plays[*c, m]
                    raw = s.score(c, m)
                    direct = m in ("Z", "F")
                    work.append(
                        (
                            raw,
                            high - raw,
                            (high - raw) / span,
                            raw == high,
                            bool(winners & result.admitted),
                            bool(winners & result.tried),
                            result.visits,
                            result.rows,
                            0 if direct else result.rows,
                            result.moves,
                            result.ns,
                            result.stop == "proof",
                            result.stop == "rows",
                            0 if direct else c[2] - result.visits,
                        )
                    )
            totals = list(map(sum, zip(*work, strict=True)))
            n = len(work)
            output["matrix"].append(
                (stage, task, p, m, n, *(x / n for x in totals[:3]), *totals[3:])
            )
    if stage == "blind":
        return
    rows = [x for s in group for x in s.plays.values()]
    shuffles = unique = 0
    if task in "DJ":
        factor = 1 if task == "D" else 11
        for s in group:
            for (_, v, _, m), play in s.plays.items():
                mode = profile(m)
                if mode:
                    count = factor * (4 if v else 1)
                    n = play.tried.bit_count()
                    shuffles += count * n
                    unique += count * (int(n > 0) if mode == "S" else n)
    output["work"].append(
        (
            stage,
            task,
            len(group),
            sum(x.unit.retries for x in group),
            sum(max(s.labels.values()) == min(s.labels.values()) for s in group),
            len(rows),
            sum(x.ns for x in rows),
            sum(x.visits for x in rows),
            sum(x.rows for x in rows),
            sum(x.rows for x in rows if x.stop != "direct"),
            sum(x.moves for x in rows),
            shuffles,
            unique,
            *map(sum, zip(*(s.clocks for s in group), strict=True)),
        )
    )


def mechanisms(output, stage, task, group):
    errors = defaultdict(list)
    cross = defaultdict(list)
    cuts = defaultdict(list)
    for s in group:
        u = s.unit
        q = {
            (mode, v): evidence.estimate(u, s.traces, mode, v)
            for mode in "IS"
            for v in (0, 1)
        }
        strata = {"all": list(combinations(s.labels, 2))}
        if task == "D":
            _, priority, _ = evidence.opening(u, 1)
            for name, same in (("same", True), ("opposite", False)):
                strata[name] = [
                    (a, b)
                    for a, b in strata["all"]
                    if ((priority[a] > 0) == (priority[b] > 0)) == same
                ]
        for key, pairs in strata.items():
            if not pairs:
                continue
            for mode in "IS":
                # Equal weight per start with a nonempty pair stratum.
                d = {a: 4 * (q[mode, 0][a] - q[mode, 1][a]) / 3 for a in s.labels}
                cov = fmean(0.75 * d[a] * d[b] for a, b in pairs)
                var = fmean(0.75 * (d[a] - d[b]) ** 2 for a, b in pairs)
                mse = [
                    fmean(
                        ((q[mode, v][a] - q[mode, v][b]) - (s.labels[a] - s.labels[b]))
                        ** 2
                        for a, b in pairs
                    )
                    for v in (0, 1)
                ]
                errors[key, mode].append((len(pairs), cov, var, *mse))
        if task != "D":
            continue
        winners = sum(
            1 << a for a, x in s.labels.items() if x == max(s.labels.values())
        )
        for p, v, budget in CASES:
            if budget != 32:
                continue
            c = (p, v, budget)
            edges, prior, root = evidence.opening(u, 4 if v else 1)
            capture = int(max(prior.values()) > 0)
            for values in "IS":
                for by in "IS":
                    multiplier = evidence.scale(q[by, v], root)
                    eight = evidence.first_cut(
                        edges, prior, p, q[values, v], multiplier
                    )
                    cross[p, v, capture, values, by].append(
                        (multiplier, not (eight & winners))
                    )
            for method in (
                *FACTORS,
                "M16",
                "T16",
                "W16",
                "IT16",
                "ST16",
                "IW16",
                "SW16",
            ):
                chosen = s.plays[*c, method].action
                lower = p and prior[chosen] < max(prior.values())
                diff = s.score(c, method) - s.score(c, "Z")
                a, b = s.cuts[*c, method]
                if method.startswith("B"):
                    a = b = s.plays[*c, method].admitted
                lost1 = not (a & winners)
                lost2 = not (b & winners) and not lost1
                error = not ((1 << chosen) & winners)
                failure = lower and diff < 0
                cuts[p, v, capture, method].append(
                    (
                        error,
                        lost1,
                        lost2,
                        error and not (lost1 or lost2),
                        diff > 0,
                        diff < 0,
                        lower,
                        failure,
                        failure and lost1,
                        failure and lost2,
                    )
                )
    for key, rows in sorted(errors.items()):
        pairs, *rest = zip(*rows, strict=True)
        output["differences"].append(
            (stage, task, *key, len(rows), sum(pairs), *map(fmean, rest))
        )
    for key, rows in sorted(cross.items()):
        scales, lost = zip(*rows, strict=True)
        output["scale"].append((stage, *key, len(rows), fmean(scales), sum(lost)))
    for key, rows in sorted(cuts.items()):
        output["cuts"].append(
            (stage, *key, len(rows), *map(sum, zip(*rows, strict=True)))
        )


HEADERS = {
    "work": "stage task starts retries flat decisions ns visits menus model_rows moves shuffled distinct_sum setup_ns solver_ns format_ns",
    "matrix": "stage task prior method decisions raw regret normalized hits admitted tried visits menus model_rows moves ns proof cap unused",
    "differences": "stage task pairs mode starts count covariance variance_difference squared_error_one squared_error_four",
    "scale": "stage prior leaf capture estimates multiplier starts mean_multiplier lost_at_eight",
    "cuts": "stage prior leaf capture method starts errors lost_at_eight newly_lost_at_four later_error better_than_z worse_than_z lower_prior costly_lower early_costly_lower second_costly_lower",
    "pairs": "stage task scope method reference starts decisions gain raw_gain se changed better worse improved lost severe_up severe_down starts_harmed conditional_harm worst best equal_menus equal_starts equal_gain menus_ratio moves_ratio ns_ratio median_ns_ratio",
    "screen": "task method development validation development_positive validation_gate qualify",
    "confirm": "task method gain lower upper panels budgets cap severe_balance union_count union_upper mechanism conditional",
}


def tables():
    return {name: [header.split()] for name, header in HEADERS.items()}
