# usage: python3 -BS test_limits.py
"""Independent analytic checks on the finite table and post hoc Stable bounds."""

import csv
import sys
import unittest
from collections import Counter
from fractions import Fraction as Q
from math import ceil, comb
from pathlib import Path


def sign(x):
    return (x > 0) - (x < 0)


def optimum(counts):
    """Sweep the sign of a − r b over every real r, with fair ties."""
    edge = sum(sign(b or a) * count for (a, b), count in counts.items())
    cuts = Counter()
    for (a, b), count in counts.items():
        if b:
            cuts[Q(a, b)] += sign(b) * count
    best = edge
    for threshold in sorted(cuts):
        edge -= 2 * cuts[threshold]
        best = max(best, edge)
    # Exactly on a cut the expected edge is the average of the adjacent edges.
    return best


def stationary(n):
    """Group independent histories by the four counts of (U,V)."""
    cells = {}
    for j in range(n + 1):
        for k in range(j + 1):
            for m in range(n - j + 1):
                u = 2 * j - n
                v = 2 * (k + m) - n
                w = 2 * (k - m) - u
                ways = comb(n, j) * comb(j, k) * comb(n - j, m)
                cells[u, v, w] = ways * 7**k * 3 ** (j - k) * 5**m
    mass = 16**n
    if sum(cells.values()) != mass:
        raise ValueError("incomplete history law")

    adjusted, informed, fixed = Counter(), Counter(), Counter()
    bayes = tie = best_tie = partial = 0
    for (u, v, w), weight in cells.items():
        a, b = (n - 1) * u, w * v - u
        adjusted[a, b] += weight
        informed[u, w] += weight
        fixed[u, w] += weight
        fixed[u, -w] += weight
        posterior = weight + cells[u, -v, -w] - cells[-u, v, -w] - cells[-u, -v, w]
        bayes += weight * sign(posterior)
        tie += weight * sign(u or -w * v)
        best_tie += weight * sign(u or 1)
        partial += weight * sign(4 * a - 3 * b)

    edges = {
        "Fixed": Q(optimum(fixed), 2),
        "Informed": optimum(informed),
        "Exact": bayes,
        "Tie": tie,
        "Perfect": best_tie,
        "Partial": partial,
        "Best": optimum(adjusted),
    }
    return {key: Q(mass + value, 2 * mass) for key, value in edges.items()}


def ridge_bounds(n, scale):
    """Bound the sign of the exact sum using rounded increments on every path."""
    width = 4 * n + 1
    mask = (1 << width) - 1
    states = {0: 1}
    error = Q(0)
    for t in range(1, n + 1):
        new = {}
        worst = 0
        while states:
            s, polynomial = states.popitem()
            for v in (-1, 1):
                raw = scale * (t - v * s)
                rounded = (raw + t // 2) // t
                worst = max(worst, abs(rounded * t - raw))
                # Every coefficient is smaller than the base, so no carries mix scores.
                up = (polynomial * (5 + 2 * v)) << (width * (2 * scale + rounded))
                down = (polynomial * (3 + 2 * v)) << (width * (2 * scale - rounded))
                new[s + v] = new.get(s + v, 0) + up + down
        states = new
        error += Q(worst, t)
    total = sum(states.values())
    if total % mask != 16**n:
        raise ValueError("lost probability")

    def tail(threshold):
        # Reduction modulo (base − 1) sums the remaining coefficients.
        weight = (total >> (width * (2 * scale * n + threshold))) % mask
        return Q(weight, 16**n)

    return tail(int(error) + 1), tail(-int(error))


def leave_variance(law, n):
    beta = [Q(0) if law == "Flat" else Q(1, 2)] * n
    if law not in ("Flat", "Stable"):
        # Only the multiset enters this order-independent formula.
        beta[n // 2 :] = [-Q(1, 2)] * (n // 2)
    answer = 0
    for b in beta:
        rest = (sum(beta) - b) / (n - 1)
        answer += 1 - Q(1, 16) - b**2 + (b - rest) ** 2
        answer += (1 - b**2 + Q(1, 16)) / (n - 1)
    return answer / n**2


class Limits(unittest.TestCase):
    def test_original_table(self):
        with Path(__file__).with_name("decisions.tsv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual(len(rows), 100)
        for n, scale in ((4, 60), (8, 840)):
            results = stationary(n)
            low, high = ridge_bounds(n, scale)
            self.assertEqual(low, high)
            results["Ridge"] = low
            for row in rows:
                if int(row["calls"]) != n:
                    continue
                name = row["rule"]
                if name == "Leave":
                    mse = leave_variance(row["law"], n)
                    self.assertEqual(f"{float(mse):.10f}", row["gap_mse"])
                if row["law"] == "Stable" and name in results:
                    self.assertEqual(f"{float(results[name]):.10f}", row["accuracy"])

    def test_post_hoc_horizons(self):
        for n, scale, bounds, points in (
            (16, 840, (867438, 867646), (841726, 867989, 878996, 879485, 882792)),
            (32, 84, (944636, 949550), (923078, 938639, 951982, 953282, 954925)),
            (64, 120, (989362, 990741), (978539, 983544, 990894, 991406, 991784)),
        ):
            scores = stationary(n)
            lo, hi = ridge_bounds(n, scale)
            shown = ("Fixed", "Tie", "Partial", "Best", "Exact")
            self.assertEqual(tuple(round(scores[k] * 10**6) for k in shown), points)
            self.assertEqual((int(lo * 10**6), ceil(hi * 10**6)), bounds)
            self.assertLessEqual(lo, hi)
            self.assertLess(scores["Fixed"], lo)
            if n == 16:
                self.assertLess(hi, scores["Tie"])
            else:
                self.assertLess(scores["Tie"], lo)
            if n == 64:
                self.assertEqual(round(scores["Perfect"] * 10**6), 984837)
                self.assertLess(scores["Perfect"], lo)
            self.assertLess(hi, scores["Partial"])
            self.assertLessEqual(scores["Partial"], scores["Best"])
            self.assertLessEqual(scores["Best"], scores["Exact"])
            self.assertLessEqual(scores["Exact"], scores["Informed"])


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS test_limits.py")
    unittest.main()
