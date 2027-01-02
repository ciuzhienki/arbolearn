"""Recompute paired value and policy losses on the opened panels."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import fmean, stdev

from label import HERE, backup, pooled

# isort: split
from collect import GROUPS
from gradient import correct
from records import HIGH, LOW, read, reveal
from report import table
from simulate import draw

# isort: split
from plans import K, Tape
from positions import Q, expect, factor

PACKETS = 1024
METHODS = ("ticket", "pooled", "anchor", "signed", "fill")


class Stats:
    def __init__(self):
        self.policy = 0.0
        self.error = 0.0
        self.worst_policy = 0.0
        self.worst_backup = 0.0
        self.negative = 0
        self.outside = 0

    def add(self, policy, error, low, value):
        self.policy += policy
        self.error += error
        self.worst_policy = max(self.worst_policy, policy)
        self.worst_backup = max(self.worst_backup, error)
        self.negative += low < -1e-12
        self.outside += abs(value) > 1.0 + 1e-12


def check_one(request):
    r, key = request
    p, q = r.prior, [x / Q for x in r.scores]
    m = tuple(factor(x, 1) for x in r.scores)
    w = [a * b for a, b in zip(p, m, strict=True)]
    z = sum(w)
    pi = [a / z for a in w]
    target = math.fsum(a * b for a, b in zip(pi, q, strict=True))
    square = math.fsum(x * x for x in pi)
    lo = tuple(a * LOW for a in p)
    hi = tuple(a * HIGH for a in p)
    total = sum(p)
    bound = 0.0
    for i, prior in enumerate(p):
        base = (total - prior) * LOW
        denom = (base + prior * HIGH) ** K
        bound += pi[i] ** 2 * (base**K / (denom - base**K))
    rng = Tape(
        sha256(b"gradient-packets-v1" + key).digest(), "tickets", r.game, len(r.moves)
    )
    results = {name: Stats() for name in METHODS}
    queries = 0
    for _ in range(PACKETS):
        plan = draw.plan(lo, hi, K, rng)
        paid = {i: (m[i], q[i]) for i in plan.needs}
        queries += len(paid)
        original = draw.evaluate(plan, {i: w[i] for i in paid}, rng)
        law, value = backup(plan, p, LOW, HIGH, paid)
        full = pooled(p, LOW, HIGH, plan.lists, {i: m[i] for i in paid})
        for name, vec in (
            ("ticket", original.teacher),
            ("pooled", full),
            ("anchor", law),
        ):
            s = math.fsum(vec.values())
            expect(
                vec.keys() <= paid.keys()
                and min(vec.values()) >= 0
                and abs(s - 1) < 1e-11,
                "law",
            )
            v = math.fsum(a * paid[i][1] for i, a in vec.items()) / s
            expect(-1 <= v <= 1 and (name != "anchor" or v == value), "bounded backup")
            error = math.fsum([square, *(x * (x - 2 * pi[i]) for i, x in vec.items())])
            expect(error >= -1e-13, "loss")
            results[name].add(max(0.0, error), (v - target) ** 2, min(vec.values()), v)

        estimate = correct(p, LOW, HIGH, plan.lists, paid)
        c = fmean(m[i] for i in paid)
        d = sum(m[i] * q[i] for i in paid) / sum(m[i] for i in paid)
        raw = [a * (m[i] if i in paid else c) for i, a in enumerate(p)]
        mass = math.fsum(raw)
        fill = [a / mass for a in raw]
        payoff = d + math.fsum(fill[i] * (q[i] - d) for i in paid)
        for name, vec, v in (
            ("signed", estimate.signed, estimate.payoff),
            ("fill", fill, payoff),
        ):
            error = math.fsum((x - y) ** 2 for x, y in zip(vec, pi, strict=True))
            results[name].add(error, (v - target) ** 2, min(vec), v)
    return (r.group, r.game), results, queries, bound


def panel(name, rows):
    result, paired = [], []
    n = len(rows) * PACKETS
    for method in METHODS:
        source = [r[1][method] for r in rows]
        result.append(
            {
                "panel": name,
                "method": method,
                "packets": n,
                "queries": sum(r[2] for r in rows) / n,
                "support_bound": fmean(r[3] for r in rows),
                "policy": math.fsum(r.policy for r in source) / n,
                "backup": math.fsum(r.error for r in source) / n,
                "worst_policy": max(r.worst_policy for r in source),
                "worst_backup": max(r.worst_backup for r in source),
                "negative": sum(r.negative for r in source),
                "outside": sum(r.outside for r in source),
            }
        )
        if method == "anchor":
            continue
        games = {}
        for game, stats, _, _ in rows:
            games.setdefault(game, []).append(
                (stats[method].error - stats["anchor"].error) / PACKETS
            )
        expect(
            len(games) == 32 and all(len(group) == 3 for group in games.values()),
            "pairs",
        )
        gains = list(map(fmean, games.values()))
        avg = fmean(gains)
        half = 2.04 * stdev(gains) / math.sqrt(len(gains))
        paired.append(
            {
                "panel": name,
                "baseline": method,
                "gain": avg,
                "low": avg - half,
                "high": avg + half,
                "wins": sum(g > 0 for g in gains),
                "losses": sum(g < 0 for g in gains),
                "worst": min(gains),
            }
        )
    return result, paired


def run(records, jobs):
    keys = reveal()
    results = []
    effects = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, groups in (("a", GROUPS[1:3]), ("b", GROUPS[3:])):
            todo = [(r, keys[g]) for g in groups for r in read(records, g, keys[g])[0]]
            rows = list(pool.map(check_one, todo))
            part, paired = panel(name, rows)
            results.extend(part)
            effects.extend(paired)
            print(name, len(todo) * PACKETS, "paired packets", flush=True)
    return {"results": table(results), "games": table(effects)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    values = run(args.records, args.jobs)
    if args.output:
        args.output.mkdir(parents=True)
    for key, content in values.items():
        path = (args.output or HERE / "tables") / (key + ".tsv")
        if args.output:
            path.write_text(content, encoding="ascii")
        else:
            expect(path.read_text(encoding="ascii") == content, "backup table " + key)
