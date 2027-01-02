"""Replay only the validation block for first occurrence and subset readouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import chain
from pathlib import Path
from statistics import fmean

from exploration import (
    HIGH,
    LOW,
    PACKETS,
    K,
    Q,
    Tape,
    backup,
    cyclic,
    draw,
    expect,
    factor,
    read,
    reveal,
    table,
)
from order import sequence
from positive import condition

LIMIT = 8


def methods(prior, plan, paid):
    def value(law):
        return sum(paid[i][1] * x for i, x in law.items())

    m = {i: reply[0] for i, reply in paid.items()}
    rows = plan.lists
    yield "anchor", backup(plan, prior, LOW, HIGH, paid)[1]
    circle = value(cyclic(prior, LOW, HIGH, rows, m))
    yield "cyclic", circle
    estimates = []
    for j in range(K):
        word = list(chain.from_iterable(rows[j:] + rows[:j]))
        for arrangement in (word, reversed(word)):
            ids = list(dict.fromkeys(arrangement))
            estimates.append(sequence(prior, LOW, HIGH, K, ids, paid)[0])
    yield "order", estimates[0]
    both = fmean(estimates[:2])
    yield "reverse", both
    yield "rotations", fmean(estimates)
    if len(m) <= LIMIT:
        circle = both = value(condition(prior, LOW, HIGH, K, m))
    yield "set_reverse", both
    yield "set_cyclic", circle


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
    rows = {}
    small = 0
    for _ in range(PACKETS):
        plan = draw.plan(lo, hi, K, rng)
        draw.evaluate(plan, {i: w[i] for i in plan.needs}, rng)
        paid = {i: (m[i], scores[i] / Q) for i in plan.needs}
        small += len(paid) <= LIMIT
        values = [v for _, v in paid.values()]
        for name, value in methods(prior, plan, paid):
            expect(min(values) - 1e-11 <= value <= max(values) + 1e-11, "score")
            rows.setdefault(name, []).append(abs(value - truth))
    return small, {
        name: (fmean(x * x for x in data), max(data)) for name, data in rows.items()
    }


def run(folder, jobs):
    key = reveal()["validation"]
    roots, _ = read(folder, "validation", key)
    expect(len(roots) == 48, "validation")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(trial, [(key, r) for r in roots]))
    rows = [r for _, r in records]
    result = []
    base = fmean(r["anchor"][0] for r in rows)
    for name in rows[0]:
        loss = fmean(r[name][0] for r in rows)
        result.append(
            {
                "method": name,
                "packets": len(rows) * PACKETS,
                "small": sum(v for v, _ in records),
                "mse": loss,
                "ratio": loss / base,
                "wins": sum(r[name][0] < r["anchor"][0] for r in rows),
                "worst": max(r[name][1] for r in rows),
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
        raise ValueError("first order table")
    print(result, end="")
