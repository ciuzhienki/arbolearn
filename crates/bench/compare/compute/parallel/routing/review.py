"""Reconstruct the entire paired comparison. A digest check binds the measured run."""

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter
from pathlib import Path

from collect import check as check_sources
from pooled import BUDGETS, LAWS, METHODS, RATES, REPEATS, pooled
from records import HERE, trials
from statistics_check import average_labels, avg, cell, error

sys.path.insert(0, str(HERE.parent / "replicas"))
import integral


def fixed():
    with (HERE.parent / "replicas/choices.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            b, rate = int(row["B"]), int(row["rate"])
            if b in BUDGETS:
                k = int(row["Local_m"])
                yield (row["law"], rate, b), (b // k, float(row["Local_rmse"]))


def tsv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(fields.split())
        for row in rows:
            writer.writerow([f"{v:.12g}" if isinstance(v, float) else v for v in row])


def verify_previous(law, rate, b, m, scores, target):
    """A six-standard-error diagnostic against an independent quadrature."""
    before = integral.cell(law.name, rate, b, m)
    if abs(before["target"] - target) > 1e-11:
        raise ArithmeticError("target mismatch")
    if (
        abs(avg(scores) - before["mean"])
        > 6 * before["sd"] / math.sqrt(REPEATS) + 1e-11
    ):
        raise ArithmeticError(("mean mismatch", law, rate, b, m))
    losses = error(scores, target)
    squared = avg(losses)
    se = math.sqrt(
        math.fsum((x - squared) ** 2 for x in losses) / (REPEATS * (REPEATS - 1))
    )
    if abs(squared - before["rmse"] ** 2) > 6 * se + 1e-11:
        raise ArithmeticError(("square mismatch", law, rate, b, m))


def allocation(n, b, empty):
    # Empty indicators are negatively correlated. Sum over independent requests.
    p = (1 - 1 / n) ** b
    joint = (1 - 2 / n) ** b if n > 1 else 0.0
    expected = REPEATS * n * p
    var = REPEATS * n * (p * (1 - p) + (n - 1) * (joint - p * p))
    if (n == 1 and empty != 0) or abs(empty - expected) > max(
        10, 8 * math.sqrt(max(var, 0.0))
    ):
        raise ValueError("unexpected count of empty proposals")
    return expected


def calibration(x, y):
    mean = avg(x)
    se = math.sqrt(math.fsum((v - mean) ** 2 for v in x) / (len(x) * (len(x) - 1)))
    return mean, y, se


def read(path):
    earlier = dict(fixed())
    output, contrasts, work, diagnostics = [], [], [], []
    point, accepted, finite = {}, {}, {}
    for law, rate, b, m, rows in trials(path):
        key = (law.name, rate, b)
        n = b // m
        target = pooled(law, rate, b, m, "Target")[1]
        single = [[r.scores[i] for r in rows] for i in range(4)]
        combined = [average_labels(rows, i) for i in range(5)]
        errors = []
        for i, rule in enumerate(METHODS):
            z, limit = pooled(law, rate, b, m, rule)
            errors.append(abs(limit - target))
            scores = single[i] if i < 4 else [r.scores[i] for r in rows]
            diagnostics.append(
                (
                    *key,
                    rule,
                    *calibration([r.mass[i] for r in rows], z),
                    *calibration([r.mass[i] * r.scores[i] for r in rows], z * limit),
                )
            )
            mean = avg(scores)
            se = math.sqrt(avg(error(scores, target)))
            ensemble = avg(combined[i])
            pool_rmse = math.sqrt(avg(error(combined[i], target)))
            ess = avg([r.ess[i] for r in rows])
            ret = law.reward(mean)
            output.append(
                (
                    *key,
                    rule,
                    1 if i == 4 else n,
                    target,
                    limit,
                    limit - target,
                    mean,
                    mean - target,
                    se,
                    ret,
                    law.optimum - ret,
                    ess,
                    ensemble,
                    ensemble - target,
                    pool_rmse,
                    law.reward(ensemble),
                )
            )
        point[key] = (errors[0], errors[1] - errors[0])
        old = earlier.pop(key, None)
        if old:
            verify_previous(law, rate, b, m, single[1], target)
        first, accepted[key] = cell(law, n, single, target, pooled=False)
        second, finite[key] = cell(law, n, combined, target, pooled=True)
        contrasts.extend((*key, *x) for x in first + second)
        misses = sum(r.missed for r in rows)
        empty = sum(r.empty for r in rows)
        shared = REPEATS * b + sum(r.extra + r.single for r in rows)
        work.append(
            (
                *key,
                n,
                REPEATS * b,
                REPEATS * n,
                REPEATS,
                REPEATS * b,
                REPEATS,
                shared,
                empty,
                allocation(n, b, empty),
                misses,
                (1 - law.upper) ** n,
                *(old if old else ("-", "-")),
                *map(int, accepted[key]),
                len(finite[key]),
            )
        )
    if earlier or len(point) != 60:
        raise ValueError("wrong set of trials or fixed controls")
    kinds = Counter(r[4] for r in contrasts)
    if kinds != {"error": 180, "return": 180, "scaled": 180, "pool": 240}:
        raise ValueError(kinds)
    return output, contrasts, work, gates(point, accepted, finite), diagnostics


def gates(point, accepted, finite):
    results = []
    for rate in RATES:
        last = [point[(law.name, rate, max(BUDGETS))] for law in LAWS]
        worst = max(p[0] for p in last)
        best = max(p[1] for p in last)
        laws = [
            sum(
                all(accepted[law.name, rate, b][i] for b in BUDGETS[-2:])
                for law in LAWS
            )
            for i in range(2)
        ]
        pools = [wins for key, wins in finite.items() if key[1] == rate]
        results.append(
            (
                rate,
                worst,
                best,
                int(worst <= 0.01 and best >= 0.05),
                *laws,
                int(laws[0] >= 2),
                int(laws[1] >= 2),
                sum(len(p) == 4 for p in pools),
                *(sum(k in p for p in pools) for k in METHODS[1:]),
            )
        )
    return results


def check(folder, dest=None):
    check_sources()
    path = folder / "requests.bin"
    if dest is None:
        if {p.name for p in folder.iterdir()} != {path.name}:
            raise ValueError("expected only paired request records")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if (HERE / "records.sha256").read_text() != f"{actual}  {path.name}\n":
            raise ValueError("record digest changed")
    else:
        dest.mkdir()
    results, pairs, work, summary, diagnostics = read(path)
    header = "rate max_error best_gain pooled laws strict engineering stronger all_four Mean Fixed Series One"
    for row in (header.split(), *summary):
        print(*row, sep="\t")
    if dest is None:
        # Keep a single small summary in the source tree.
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "screen.tsv"
            tsv(out, header, summary)
            if out.read_bytes() != (HERE / "screen.tsv").read_bytes():
                raise ArithmeticError("screen changed")
        return
    tsv(dest / "screen.tsv", header, summary)
    fields = "law rate B "
    tsv(
        dest / "matrix.tsv",
        fields
        + "method labels target limit shift score bias rmse return regret ess pool bias16 rmse16 return16",
        results,
    )
    tsv(
        dest / "paired.tsv",
        fields + "control contrast mean low high safe_low safe_high gain20 worst",
        pairs,
    )
    tsv(
        dest / "work.tsv",
        fields
        + "n returns proposals one_proposals routing batches physical empty expected_empty missed miss_prob tuned_n tuned_rmse single strict wins16",
        work,
    )
    tsv(
        dest / "calibration.tsv",
        fields + "method mass expected mass_se weighted prediction weighted_se",
        diagnostics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, help="Write new calculations into a fresh directory"
    )
    args = parser.parse_args()
    check(args.records, args.out)
