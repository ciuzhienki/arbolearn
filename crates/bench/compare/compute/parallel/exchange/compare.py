"""Enumerate the frozen improvement comparisons, with no drawing or fitting."""

import argparse
import csv
import math
import sys
from pathlib import Path

from moments import laws, step

PARALLEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARALLEL / "race"))
import dispersion as d
from law import law, moments, poisson, tilt

c = d.c


def factors(case, k):
    r, s = case.q

    def label(mean, fixed):
        x = mean**k
        if fixed:
            return x, x * x, int(x == 1), int(0 < x < 1)
        return x, x, x, 0

    return step(case.second, label(r, False), label(s, case.fixed_second))


def check(a, b):
    if not math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11):
        raise ArithmeticError((a, b))


def controls():
    with (PARALLEL / "proposals/group.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for name, pre in (("Group", ""), ("Split", "Split_")):
                yield (
                    (row["case"], int(row["rate"]), int(row["B"]), name),
                    (float(row[pre + "second"]), float(row[pre + "RMSE"])),
                )


def rows():
    ref = dict(controls())
    cap = max(c.CAPS)
    for case in c.CASES:
        p = case.second
        terms = [None] + [factors(case, k) for k in range(1, cap + 1)]
        delta = case.q[1] - case.q[0]
        for rate in c.RATES:
            want = tilt(case.prior, case.q, rate)[1]
            prior = d.packets(case, rate, cap)["Batch"]
            for b, (work, results) in enumerate(laws(p, poisson(rate, cap), terms)):
                if b not in c.CAPS:
                    continue
                path = law(poisson(rate, b), moments(case.prior, case.q, b))
                check(work.calls, path.calls)
                check(work.groups + 1, path.lengths)
                check(work.fall, path.fallback)
                check(
                    results["First"].draws,
                    work.groups + work.zero + prior[b].residual_positive,
                )
                check(results["Share"].draws, path.proposals)
                check(results["First"].second, prior[b].second)
                check(results["First"].terminal, prior[b].residual_square)
                for method, y in results.items():
                    check(y.mean, prior[b].mean)
                    for kind in (False, True):
                        if (
                            y.error(want, p, kind)
                            > results["First"].error(want, p, kind) + 1e-10
                            and method == "Ends"
                        ):
                            raise ArithmeticError("reversal")
                        if (
                            not case.fixed_second
                            and method == "Share"
                            and y.error(want, p, kind)
                            > results["Ends"].error(want, p, kind) + 1e-10
                        ):
                            raise ArithmeticError("binary shares")
                    yield (
                        case.name,
                        rate,
                        b,
                        method,
                        want,
                        y.mean,
                        delta * (1 - y.mean),
                        y.error(want, p, True),
                        y.error(want, p, False),
                        work.calls,
                        work.groups + 1,
                        y.draws,
                        work.groups + work.zero,
                        y.uniforms,
                    )
                for method in ("Group", "Split"):
                    mean, rmse = ref.pop((case.name, rate, b, method))
                    if method == "Split":
                        exact = d.split(case, rate, b).errors(want, p)[2]
                        draws = int(not b)
                        known = 0
                    else:
                        exact = rmse if b else abs(want - p)
                        draws = max(1, b)
                        known = b
                    yield (
                        case.name,
                        rate,
                        b,
                        method,
                        want,
                        mean,
                        delta * (1 - mean),
                        rmse,
                        exact,
                        b,
                        0,
                        draws,
                        known,
                        0,
                    )
    if ref:
        raise ArithmeticError("unmatched control")


def summary():
    cells = {}
    for case, rate, b, method, *metrics in rows():
        if b:
            cells.setdefault((case, rate, b), {})[method] = metrics
    c.emit(
        (
            "terminal",
            "subset",
            "method",
            "control",
            "won",
            "tied",
            "lost",
            "gain20",
            "best",
            "pairs",
        )
    )
    for error, index in (("sampled", 3), ("exact", 4)):
        for name, skip in (
            ("all", ()),
            ("unequal", ("Tied",)),
            ("binary", ("Noise", "Tied")),
        ):
            for method in ("Ends", "Share"):
                for control in ("First", "Ends", "Group", "Split"):
                    if method == control:
                        continue
                    cases = {
                        key: (v[method][index], v[control][index])
                        for key, v in cells.items()
                        if key[0] not in skip
                    }
                    better = {key for key, (x, y) in cases.items() if x < y - 1e-10}
                    more = sum(x > y + 1e-10 for x, y in cases.values())
                    count = sum(x <= 0.8 * y for x, y in cases.values())
                    best = max(1 - x / y for x, y in cases.values() if y > 0)
                    pairs = max(
                        sum(
                            all((item.name, rate, b) in better for b in (32, 128))
                            for item in c.CASES
                            if item.q[0] != item.q[1]
                        )
                        for rate in c.RATES
                    )
                    c.emit(
                        (
                            error,
                            name,
                            method,
                            control,
                            len(better),
                            len(cases) - len(better) - more,
                            more,
                            count,
                            best,
                            pairs,
                        )
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Count comparisons and check both promotion criteria.",
    )
    if parser.parse_args().summary:
        return summary()
    c.emit(
        (
            "case",
            "rate",
            "B",
            "method",
            "target",
            "second",
            "regret",
            "sampled",
            "exact",
            "issued",
            "lengths",
            "proposals",
            "known_proposals",
            "tickets",
        )
    )
    for row in rows():
        c.emit(row)


if __name__ == "__main__":
    main()
