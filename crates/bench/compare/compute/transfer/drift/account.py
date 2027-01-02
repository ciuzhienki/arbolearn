# usage: python3 -BS account.py --records DIR [--summaries NEW_DIR]
"""Count selection work and cross the saved policies after opening the panels."""

import argparse
import csv
import lzma
import statistics as st
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from collect import HERE, ROOT, check, panels
from model import BUDGETS, LIMITS, LOOKBACK, SCHEDULES, require
from report import row
from review import expect


def keys(x, c, r):
    """Use the literal decision histories to find the three later keys."""
    own = 0
    for t, report in enumerate(r[:3], 1):
        own = 2 * own + report
        yield (2, 10, 42)[t - 1] + (x << (2 * t)) + ((c >> (3 - t)) << t) + own


@lru_cache
def paths(guess, accuracy):
    cases = []
    for x, c in product(range(2), range(8)):
        right = (c if x else c ^ 7).bit_count()
        chance = accuracy**right * (100 - accuracy) ** (3 - right)
        for r in product((0, 1), repeat=4):
            stage = []
            for t, a in enumerate(r):
                votes = 2 * (c >> (3 - t)).bit_count()
                one = guess if votes == t else 100 * int(votes > t)
                match = one if a else 100 - one
                stage.append(
                    chance
                    * (6 * match + 200 * (a == x) - 100 * (t > 0 and a != r[t - 1]))
                )
            indices = [
                k + (0 if a else 170) for a, k in zip(r[1:], keys(x, c, r), strict=True)
            ]
            miss = 800 * chance * int(r[-1] != (c.bit_count() >= 2))
            cases.append((2 * x + r[0], *indices, *stage, miss))
    return cases


def conditional(votes, law):
    """Condition on each bit and opening report, then integrate every later path."""
    weights = tuple(votes) + tuple(8 - v for v in votes)
    sums = [[0] * 5 for _ in range(4)]
    for key, i, j, k, a, b, c, d, miss in paths(*law):
        mass = weights[i] * weights[j] * weights[k]
        cell = sums[key]
        cell[0] += mass * a
        cell[1] += mass * b
        cell[2] += mass * c
        cell[3] += mass * d
        cell[4] += mass * miss
    return tuple(tuple(v / (512 * 800 * 100**3) for v in group) for group in sums)


@lru_cache
def greedy(n, observed, law):
    votes = []
    for t in range(4):
        for x, c, r in product(range(2), range(1 << t), range(1 << t)):
            ones = 2 * c.bit_count()
            scale = n + 2
            bias = observed + 1 if ones == t else scale * int(ones > t)
            gap = 6 * (2 * bias - scale) + scale * (4 * x - 2)
            if t:
                gap += scale * (2 * (r & 1) - 1)
            votes.append(8 * int(gap > 0))
    return (votes[0] / 8, votes[1] / 8), conditional(votes, law)


def stage_means(parts, p, start):
    x, y = start
    weights = ((1 - p) * (1 - x), (1 - p) * x, p * (1 - y), p * y)
    values = [
        sum(w * v for w, v in zip(weights, group, strict=True))
        for group in zip(*parts, strict=True)
    ]
    return (*values, sum(values[:4]) / 4)


def cross(fields, settings, results):
    seed, law, t = fields[:3]
    q = 75 if int(seed) % 2 == 0 else 25
    model = q, 65 if law == "noisy" else 75
    p = SCHEDULES[law][int(t)] / 100
    votes = (0, 0, *map(int, fields[11]))
    empirical = conditional(votes, model)
    mode = conditional([8 if v > 4 else 0 if v < 4 else 4 for v in votes], model)
    first, direct = greedy(int(fields[3]), int(fields[4]), model)
    gg = stage_means(direct, p, first)
    require(abs(gg[-1] - float(fields[33])) < 1e-12, "greedy check")
    roots = [
        {n: int(v) / n for n, v in zip(LIMITS, fields[i : i + 8], strict=True)}
        for i in (12, 20)
    ]
    for n in BUDGETS:
        k = int(fields[8][settings[n]])
        start = roots[0][n * (8 - k) // 8], roots[1][n * k // 8]
        aa = stage_means(empirical, p, start)
        ad = stage_means(direct, p, start)
        ga = stage_means(empirical, p, first)
        am = stage_means(mode, p, start)
        require(aa[0] == ad[0] == am[0] and ga[0] == gg[0], "different opening")
        for label, v in (
            ("search_search", aa),
            ("search_greedy", ad),
            ("greedy_search", ga),
            ("greedy_greedy", gg),
            ("search_mode", am),
        ):
            results[law, n, label].append(v)


def accounts(folder):
    check("source.sha256", ROOT)
    check("selection.sha256", HERE)
    runs = panels()
    require(expect(folder, runs) == check("records.sha256", folder), "records")
    with (HERE / "selection.tsv").open() as choices:
        settings = {
            int(line["budget"]): LOOKBACK.index(int(line["adaptive"]))
            for line in csv.DictReader(choices, delimiter="\t")
        }
    ledger = row(
        "panel",
        "scope",
        "streams",
        "cold_starts",
        "candidate_sums",
        "loss_terms",
        "minimum_comparisons",
        "tie_checks",
        "decay_games",
        "discounted_counts",
        "policy_scores",
    )
    results = defaultdict(list)
    for panel, _, n in runs:
        active = panel in ("a", "b")
        streams = n * (5 if active else 3)
        probes = [0] * 5
        count = 0
        with lzma.open(folder / (panel + ".tsv.xz"), "rt") as f:
            for fields in csv.reader(f, delimiter="\t"):
                count += 1
                for j, choice in enumerate(fields[9][:5]):
                    probes[j] += 5 - int(choice)
                if active:
                    cross(fields, settings, results)
        require(count == 8 * streams, "batch count")
        for scope, index in (
            ("shared", range(5)),
            *((n, [settings[n]]) for n in BUDGETS),
        ):
            sums = count * 5 * len(index)
            terms = (
                streams * 5 * sum(min(t, LOOKBACK[j]) for t in range(8) for j in index)
            )
            scans = sum(probes[j] for j in index)
            decays = streams * 5 * 56 if scope == "shared" else 0
            validation = 40 * count if scope == "shared" and not active else 0
            ledger += row(
                panel,
                scope,
                streams,
                streams,
                sums,
                terms,
                4 * sums // 5,
                scans,
                decays,
                2 * decays,
                validation,
            )
    report = row(
        "schedule",
        "budget",
        "policy",
        "first",
        "second",
        "third",
        "fourth",
        "final_mismatch",
        "mean",
    )
    with (HERE / "summary.tsv").open() as table:
        original = {
            (r["schedule"], int(r["budget"])): r
            for r in csv.DictReader(table, delimiter="\t")
        }
    require(len(results) == 50, "crossed policies")
    for (law, n, label), scores in results.items():
        require(len(scores) == 6144, "batch sample")
        values = list(map(st.fmean, zip(*scores, strict=True)))
        if label in ("greedy_greedy", "search_search"):
            name = "adaptive" if label == "search_search" else "greedy"
            require(
                abs(float(original[law, n][name]) - values[-1]) < 5.001e-10,
                "mean check",
            )
        report += row(law, n, label, *values)
    return {"selection-cost.tsv": ledger, "hybrids.tsv": report}


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS account.py --records DIR [--summaries NEW_DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    try:
        out = accounts(args.records)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, text in out.items():
            if args.summaries:
                (args.summaries / name).write_bytes(text.encode())
            else:
                require(
                    (HERE / name).read_bytes() == text.encode(), f"mismatch in {name}"
                )
        print("Verified the additional ledger and all post hoc policy crosses")
    except (ValueError, OSError, EOFError, lzma.LZMAError) as exc:
        raise SystemExit(f"Accounting failed. {exc}") from exc


if __name__ == "__main__":
    main()
