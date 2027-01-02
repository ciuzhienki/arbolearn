"""Compare bounded backup mechanisms on the opened validation menus."""

import argparse
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from value import balanced, fold, mirror, progressive

# isort: split
from bounded.label import backup
from gradient import correct
from orbits.windows import cyclic, paired
from records import HIGH, LOW, read, reveal
from report import table

# isort: split
from plans import K, Tape, draw
from positions import Q, expect, factor

PACKETS = 128


def methods(plan, original, prior, paid):
    def value(weights):
        return math.fsum(paid[i][1] * w for i, w in weights.items())

    m = {i: reply[0] for i, reply in paid.items()}
    rows = plan.lists
    yield "ticket", value(original.teacher)
    yield "fill", fill(prior, paid)
    yield "signed", correct(prior, LOW, HIGH, rows, paid).payoff
    yield "anchor", backup(plan, prior, LOW, HIGH, paid)[1]
    for candidate in (paired, cyclic):
        yield candidate.__name__, value(candidate(prior, LOW, HIGH, rows, m))
    for candidate in (balanced, progressive, mirror):
        yield candidate.__name__, fold(candidate, prior, LOW, HIGH, rows, paid)


def fill(prior, paid):
    x = sum(m for m, _ in paid.values())
    d = math.fsum(m * q for m, q in paid.values()) / x
    z = (sum(prior) - sum(prior[i] for i in paid)) * x / len(paid)
    w = {i: prior[i] * m for i, (m, _) in paid.items()}
    return (z * d + math.fsum(w[i] * q for i, (_, q) in paid.items())) / (
        z + sum(w.values())
    )


def trial(request):
    key, root = request
    rng = Tape(
        sha256(b"envelope-value-dev-1" + key).digest(),
        "tickets",
        root.game,
        len(root.moves),
    )
    prior, scores = root.prior, root.scores
    m = [factor(q, 1) for q in scores]
    w = [p * x for p, x in zip(prior, m, strict=True)]
    truth = sum(x * q for x, q in zip(w, scores, strict=True)) / (Q * sum(w))
    lo, hi = [p * LOW for p in prior], [p * HIGH for p in prior]
    risks = defaultdict(list)
    outside = defaultdict(int)
    extra = defaultdict(int)
    for _ in range(PACKETS):
        plan = draw.plan(lo, hi, K, rng)
        original = draw.evaluate(plan, {i: w[i] for i in plan.needs}, rng)
        paid = {i: (m[i], scores[i] / Q) for i in plan.needs}
        values = [v for _, v in paid.values()]
        lower, upper = min(values), max(values)
        for name, value in methods(plan, original, prior, paid):
            expect(math.isfinite(value), "nonfinite estimate")
            if name != "signed":
                expect(abs(value) <= 1 + 1e-11, "outside global range")
            outside[name] += not lower - 1e-11 <= value <= upper + 1e-11
            extra[name] += abs(value) > 1 + 1e-11
            risks[name].append(abs(value - truth))
    return {
        name: (fmean(x * x for x in data), max(data), outside[name], extra[name])
        for name, data in risks.items()
    }


def run(folder, jobs):
    key = reveal()["validation"]
    roots, _ = read(folder, "validation", key)
    expect(len(roots) == 48, "validation")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(trial, [(key, r) for r in roots]))
    result = []
    base = fmean(r["anchor"][0] for r in rows)
    for name in rows[0]:
        loss = fmean(r[name][0] for r in rows)
        result.append(
            {
                "method": name,
                "packets": len(rows) * PACKETS,
                "mse": loss,
                "ratio": loss / base,
                "wins": sum(r[name][0] < r["anchor"][0] for r in rows),
                "worst": max(r[name][1] for r in rows),
                "outside_paid": sum(r[name][2] for r in rows),
                "outside": sum(r[name][3] for r in rows),
            }
        )
    return table(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", required=True, type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = run(args.records, args.jobs)
    if args.check and result != Path(__file__).with_suffix(".tsv").read_text():
        raise ValueError("development table")
    print(result, end="")
