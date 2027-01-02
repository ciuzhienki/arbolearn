"""Rebuild held-out game contrasts without rerunning Burn or the network service."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

from data import HERE, NAMES, RATES, SEEDS, Example, panels
from holdout import GROUPS, read
from positions import Q, expect
from report import table
from selection import choose, gain, models, probabilities, selected

ORDER = ("prior", "power", *NAMES)
PRIMARY = ("prior", "fill", "prefix", "power")


def metrics(e, model):
    prob = probabilities(e, model)
    q = e.menu.scores
    old = max(range(len(q)), key=e.menu.prior.__getitem__)
    best = max(range(len(q)), key=prob.__getitem__)
    before = q[old]
    score = q[best]
    optimal = max(q)
    return {
        "gain": gain(e, prob),
        "expected": math.fsum(x * y for x, y in zip(prob, q, strict=True)) / Q,
        "mode": score / Q,
        "regret": (optimal - score) / Q,
        "hit": int(score == optimal),
        "loss": int(score < before),
        "severe": int(before - score > Q // 10),
        "change": (score - before) / Q,
    }


def evaluate(examples, fits, settings):
    summary = []
    per_game = {}
    for m in ORDER:
        rows = []
        games = defaultdict(list)
        seeds = []
        for s in SEEDS:
            sample = []
            model = selected(fits, settings, m, s)
            for e in examples:
                one = metrics(e, model)
                sample.append(one["gain"])
                games[e.menu.group, e.menu.game].append(one["gain"])
                rows.append(one)
            seeds.append(fmean(sample))
        expect(
            len(games) == 32 and all(len(v) == 3 * len(SEEDS) for v in games.values()),
            "pairing",
        )
        per_game[m] = {key: fmean(vals) for key, vals in games.items()}
        avg = {k: fmean(row[k] for row in rows) for k in rows[0]}
        summary.append(
            {
                "method": m,
                **avg,
                "worst": min(row["change"] for row in rows),
                "seed_min": min(seeds),
                "seed_max": max(seeds),
                "seed_sd": stdev(seeds),
            }
        )
    effects = []
    signed = per_game["signed"]
    for name, target in per_game.items():
        if name == "signed":
            continue
        diff = [signed[k] - target[k] for k in signed]
        mean = fmean(diff)
        se = stdev(diff) / math.sqrt(len(diff))
        primary = name in PRIMARY
        effects.append(
            {
                "baseline": name,
                "mean": mean,
                "se": se,
                "low95": mean - 2.04 * se,
                "high95": mean + 2.04 * se,
                "wins": sum(x > 0 for x in diff),
                "losses": sum(x < 0 for x in diff),
                "worst": min(diff),
                "lower": mean - 2.5 * se if primary else "NA",
                "passed": int(mean > 2.5 * se) if primary else "NA",
            }
        )
    return table(summary), table(effects)


def cost(fits, charges):
    sheet = []
    for name in NAMES:
        idx = {"prefix": 1, "dense": 2}.get(name, 0)
        counts = [c[idx] for c in charges]
        selected = [fits[name, s, r] for s in SEEDS for r in RATES]
        sheet.append(
            {
                "method": name,
                "fits": len(selected),
                "queries_per_fit": fmean(counts),
                "queries_all_seeds": sum(counts),
                "action_rows": selected[0]["rows"],
                "fit_ms": median(r["fit_ns"] for r in selected) / 1e6,
                "validation_ms": median(r["validation_ns"] for r in selected) / 1e6,
                "max_gradient_error": max(r["max_error"] for r in selected),
                "peak_target": max(r["peak"] for r in selected),
            }
        )
    return table(sheet)


def review(records):
    train, valid = panels(records)
    student = records / "student"
    fits, charges = models(student, train, valid, audit=True)
    settings, selection = choose(fits, valid)
    expect(
        selection == (HERE / "selection.tsv").read_text(encoding="ascii"),
        "changed choices",
    )
    history = {r.menu.moves for r in train + valid}
    keys = [
        bytes.fromhex(line) for line in (HERE / "reveal.txt").read_text().splitlines()
    ]
    expect(len(set(keys)) == len(GROUPS), "different keys")
    examples = []
    service = []
    for name, key in zip(GROUPS, keys, strict=True):
        rows, stats = read(student, name, key)
        for r in rows:
            expect(r.moves not in history, "shared history")
            history.add(r.moves)
            examples.append(Example(r))
        service.append(stats)
    results, checks = evaluate(examples, fits, settings)
    return {
        "results": results,
        "games": checks,
        "cost": cost(fits, charges),
        "service": table(service),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    results = review(args.records)
    if args.output:
        args.output.mkdir(parents=True)
    for name, data in results.items():
        path = (args.output or HERE / "tables") / (name + ".tsv")
        if args.output:
            path.write_text(data, encoding="ascii")
        else:
            expect(path.read_text(encoding="ascii") == data, "student table " + name)
    print(results["games"], end="")
