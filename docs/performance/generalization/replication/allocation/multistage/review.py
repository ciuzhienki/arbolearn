"""Independently reconstruct both stages from the 15 integer vote counts."""

import csv
import lzma
import math
import statistics
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANELS = (5177001, 5287001)
BELIEFS = (8, 5, 2)
RULES = ("equal", "split", "reach")
BITS = (0, 1)
METRICS = (
    "guesser",
    "reporter",
    "honest_game",
    "truth",
    "guess_switch",
    "report_switch",
)
TOL = 1e-12


def require(ok, note):
    if not ok:
        raise ValueError(note)


def allocate(probabilities):
    n = len(probabilities)
    require(sum(probabilities) == 1, "reach mass")
    quotas = [p * n * 24 for p in probabilities]
    extra = [int(q) for q in quotas]
    order = sorted(range(n), key=lambda i: extra[i] - quotas[i])
    for i in order[: 24 * n - sum(extra)]:
        extra[i] += 1
    return [x + 8 for x in extra]


def visits(major, belief, rule, first):
    prior = [Fraction(belief if b == major else 10 - belief, 10) for b in BITS]
    budgets = [32] * 15
    if rule != "equal" and belief != 5:
        budgets[1:3] = [48 if p > Fraction(1, 2) else 16 for p in prior]
    if rule == "reach":
        chance = {
            (b, c): prior[b] * Fraction(9 if b == c else 1, 10)
            for b in BITS
            for c in BITS
        }
        public, private = [], []
        for c in BITS:
            for g in (1 - first[0], first[0]):
                public.append(sum(chance[b, c] for b in BITS) * g)
        for b in BITS:
            for c in BITS:
                for r in (1 - first[b + 1], first[b + 1]):
                    private.append(chance[b, c] * r)
        budgets[3:] = allocate(public) + allocate(private)
    return budgets


def closing(policy, role, cue):
    first = policy[role]
    key = 3 + role * 4 + cue * 2
    no, yes = policy[key : key + 2]
    switched = (1 - first) * no + first * (1 - yes)
    return (1 - first) * no + first * yes, switched


def score(major, public, private):
    """Given bit and cue the players randomize independently."""
    guesser = reporter = honest = truth = g_switch = r_switch = 0.0
    for bit in BITS:
        for cue in BITS:
            probability = (0.8 if bit == major else 0.2) * (0.9 if cue == bit else 0.1)
            g, gs = closing(public, 0, cue)
            r, rs = closing(private, bit + 1, cue)
            g_switch += probability * gs
            r_switch += probability * rs
            for guess, report in ((public[0], private[bit + 1]), (g, r)):
                correct = guess if bit else 1 - guess
                true_report = report if bit else 1 - report
                match = guess * report + (1 - guess) * (1 - report)
                guesser += probability * 0.5 * match
                reporter += probability * 0.25 * true_report * (1 + correct)
                honest += probability * 0.5 * correct
                truth += probability * 0.5 * true_report
    return (
        guesser - g_switch / 16,
        reporter - r_switch / 16,
        honest - g_switch / 16,
        truth,
        g_switch,
        r_switch,
    )


def profiles(rows, seed, major):
    result = {}
    for belief in BELIEFS:
        for rule in RULES:
            raw = next(rows, None)
            require(
                raw and raw[:5] == ["stages", str(seed), str(major), str(belief), rule],
                "record order",
            )
            counts = list(map(int, raw[5:-2]))
            require(len(counts) == 30, "vote count")
            budgets, yes = counts[::2], counts[1::2]
            require(
                all(0 <= y <= n and n >= 8 for n, y in zip(budgets, yes, strict=True)),
                "visit range",
            )
            require(3 * sum(budgets[:3]) + sum(budgets[3:]) == 672, "cost")
            probs = [Fraction(y, n) for n, y in zip(budgets, yes, strict=True)]
            require(budgets == visits(major, belief, rule, probs[:3]), "allocation")
            p = tuple(map(float, probs))
            for expected, value in zip(score(major, p, p)[:2], raw[-2:], strict=True):
                require(abs(expected - float(value)) < TOL, "joint utility")
            result[belief, rule] = p
        equal, split, reach = [result[belief, r] for r in RULES]
        require(equal[0] == split[0] and split[:3] == reach[:3], "opening drift")
        if belief == 5:
            require(equal == split, "even split")
    return result


def comparisons():
    for belief in BELIEFS:
        for reference in ("equal", "split"):
            yield (belief, "reach"), (belief, reference)
        yield (belief, "split"), (belief, "equal")
    for rule in RULES:
        for alternative in (5, 2):
            yield (8, rule), (alternative, rule)


def effects(major, a, b):
    """Change from b to a, averaged over both opposing policies."""
    aa, bb = score(major, a, a), score(major, b, b)
    ab, ba = score(major, a, b), score(major, b, a)
    for i in range(len(METRICS)):
        total = aa[i] - bb[i]
        actor = 0.5 * (aa[i] - ba[i] + ab[i] - bb[i])
        opponent = 0.5 * (aa[i] - ab[i] + ba[i] - bb[i])
        require(abs(actor + opponent - total) < TOL, "crossed payoffs")
        yield aa[i], bb[i], total, actor, opponent


def panel(rows, first):
    results = defaultdict(list)
    for seed in range(first, first + 256):
        samples = [profiles(rows, seed, major) for major in BITS]
        for belief in BELIEFS:
            for rule in RULES:
                require(
                    samples[0][belief, rule] == samples[1][10 - belief, rule],
                    "orientation",
                )
        for left, right in comparisons():
            paired = [effects(m, s[left], s[right]) for m, s in enumerate(samples)]
            for metric, low, high in zip(METRICS, *paired, strict=True):
                results[*left, *right, metric].append(
                    tuple((x + y) * 0.5 for x, y in zip(low, high, strict=True))
                )
    return results


def main():
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(
        [
            "panel",
            "belief",
            "allocation",
            "vs_belief",
            "vs_allocation",
            "metric",
            "n",
            "value",
            "reference",
            "delta",
            "se",
            "wins",
            "ties",
            "losses",
            "guesser_effect",
            "reporter_effect",
        ]
    )
    with lzma.open(HERE / "stages.csv.xz", "rt") as data:
        rows = csv.reader(data)
        for first in PANELS:
            for key, samples in panel(rows, first).items():
                n = len(samples)
                values = list(zip(*samples, strict=True))
                delta = values[2]
                wins = sum(d > TOL for d in delta)
                losses = sum(d < -TOL for d in delta)
                se = statistics.stdev(delta) / math.sqrt(n)
                means = [f"{statistics.fmean(xs):.10f}" for xs in values]
                out.writerow(
                    [
                        first,
                        *key,
                        n,
                        *means[:3],
                        f"{se:.10f}",
                        wins,
                        n - wins - losses,
                        losses,
                        *means[3:],
                    ]
                )
        require(next(rows, None) is None, "extra records")


if __name__ == "__main__":
    main()
