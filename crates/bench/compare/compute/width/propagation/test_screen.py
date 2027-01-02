"""Check the arithmetic against independent small recurrences and closed forms."""
# usage: python3 -BS test_screen.py

import unittest
from fractions import Fraction as F
from itertools import combinations
from math import prod
from statistics import mean

from certificate import certificate_range, choose, interval, joint, minimum
from screen import ALL, MASKS, SAFE, adaptive, binary, summaries, table, truth


class Propagation(unittest.TestCase):
    def test_equal_inputs_do_not_neutralize_branching(self):
        for m in range(1, 5):
            matrix = [[F(1, 2)] * 2 for _ in range(m)]
            self.assertEqual(binary(matrix, True), 1 - F(3, 4) ** m)
            self.assertEqual(binary(matrix, False), F(3, 4) ** m)
        self.assertEqual(truth("Offer", 0, 0), (F(175, 256), F(303, 512)))
        self.assertEqual(truth("Demand", 0, 0), (F(81, 256), F(209, 512)))

    def test_middle_budget_patterns(self):
        def pattern(mask):
            return tuple(sorted(((mask >> i) & 3).bit_count() for i in range(0, 8, 2)))

        masks = [sum(1 << i for i in indices) for indices in combinations(range(8), 4)]
        self.assertEqual(len(masks), 70)
        self.assertEqual(
            {pattern(m) for m in masks},
            {pattern(m) for m in MASKS.values() if m.bit_count() == 4},
        )

    def test_closed_forms_equal_integer_world_oracle(self):
        for order in SAFE:
            for mask in MASKS.values():
                for seen in range(256):
                    if seen & mask != seen:
                        continue
                    exact = truth(order, mask, seen)
                    other = truth(
                        "Demand" if order == "Offer" else "Offer", mask, seen ^ mask
                    )
                    self.assertEqual(tuple(1 - x for x in other), exact)
                    values = summaries(order, mask, seen)
                    self.assertEqual(exact, (values["independent"], values["shared"]))
                    if mask == ALL:
                        self.assertEqual(exact[1], values["M"])

    def test_nonnegative_loss_terms_and_strong_count_baseline(self):
        for order, safe in SAFE.items():
            for mask in MASKS.values():
                rows = table(order, mask)
                for full, paid, kept, achieved in rows.values():
                    self.assertTrue(full >= paid >= kept >= achieved)
                for i, law in enumerate(("Independent", "Shared/Delayed")):
                    # Count only. Average the true payoffs of all complete worlds with a given visible count.
                    groups = [[] for _ in range(1 + mask.bit_count())]
                    for s in range(256):
                        groups[(s & mask).bit_count()].append(truth(order, ALL, s)[i])
                    best = sum(len(g) * max(safe, mean(g)) for g in groups) / 256
                    self.assertEqual(rows[law, "count"].achieved, best)
                    self.assertEqual(rows[law, "T"].kept, best)
                    if mask.bit_count() == 4:
                        self.assertGreaterEqual(
                            adaptive(order)[i], rows[law, "count"].paid
                        )
                        self.assertLessEqual(
                            adaptive(order)[i], rows[law, "count"].full
                        )


class PostHoc(unittest.TestCase):
    def test_exact_short_circuit_or_its_dual(self):
        lower, upper = certificate_range(4, 2, F(1, 4), F(3, 4))
        self.assertEqual((lower, upper), (F(36975, 65536), F(41911, 65536)))
        mixed, pair = certificate_range(6, 2, F(1, 4), F(3, 4))
        self.assertGreater(mixed, pair)
        self.assertGreater(mixed, SAFE["Offer"])
        self.assertLess(1 - F(15, 16) ** 6, SAFE["Offer"])
        for order, safe in SAFE.items():
            work = []
            for signal in range(256):
                probes = []

                def read(i, probes=probes, signal=signal):
                    self.assertNotIn(i, probes)
                    probes.append(i)
                    return bool(signal & (1 << i))

                action = choose(order, read)
                work.append(len(probes))
                for target in truth(order, ALL, signal):
                    self.assertNotEqual(target, safe)
                    self.assertEqual(action, target > safe)
            self.assertEqual(max(work), 8)
            self.assertEqual(F(sum(work), 256), minimum(4, 0))
            self.assertEqual(minimum(4, 0), F(525, 128))

    def test_informative_thresholds_from_all_forecasts(self):
        for n in range(1, 7):
            for order, safe in SAFE.items():
                # Count winning assignments among 16 possible outcome draws per row.
                scores = {False: [], True: []}
                for signal in range(4**n):
                    w = [1 + 2 * ((signal >> j) & 1) for j in range(2 * n)]
                    pairs = list(zip(w[::2], w[1::2], strict=True))
                    if order == "Offer":
                        wins = 16**n - prod(16 - a * b for a, b in pairs)
                        best = max(min(pair) for pair in pairs)
                    else:
                        wins = prod(16 - (4 - a) * (4 - b) for a, b in pairs)
                        best = min(max(pair) for pair in pairs)
                    accept = choose(order, lambda i, s=signal: (s >> i) & 1, rows=n)
                    self.assertEqual(accept, best == 3)
                    scores[accept].append(F(wins, 16**n))
                low = max(F(1, 4), max(scores[False]))
                high = min(F(3, 4), min(scores[True]))
                self.assertEqual(
                    interval(order, n), (low, high) if low < high else None
                )
                self.assertEqual(low <= safe < high, n == 4)
                self.assertEqual(low < high, n <= 5)

    def test_strict_threshold_acceptance_and_constant_choices(self):
        for order, limits in [("Offer", (36975, 41911)), ("Demand", (23625, 28561))]:
            lo, hi = (F(x, 65536) for x in limits)
            self.assertEqual(interval(order, 4), (lo, hi))
            for cost in (0, lo, hi, 1):
                differences = []
                for signal in range(256):
                    independent, greedy = truth(order, ALL, signal)
                    if (greedy > cost) != (independent > cost):
                        differences.append(independent)
                # At the upper edge the tie changes the action but costs nothing.
                self.assertEqual(bool(differences), cost == hi)
                self.assertTrue(all(x == cost for x in differences))

    def test_rows_that_hide_different_optimal_actions(self):
        low, high, safe = F(1, 4), F(3, 4), SAFE["Offer"]
        for n in range(1, 4):
            self.assertLess(binary([[high, high]] + [[low, low]] * (n - 1), True), safe)
            self.assertEqual(binary([[high, high]] * n, True) > safe, n >= 2)
        for n in range(5, 17):
            self.assertGreater(binary([[low, high]] * n, True), safe)
            self.assertEqual(binary([[low, low]] * n, True) > safe, n == 16)

    def test_optimal_remaining_cost(self):
        for n in range(5):
            for m in range(5 - n):
                a = F(1, 2) ** m
                self.assertEqual(
                    minimum(n, m), 2 * (1 - a) + 6 * a * (1 - F(3, 4) ** n)
                )

    def test_calibration_does_not_identify_dependence(self):
        for signal in range(256):
            for overlap in [False, True]:
                worlds = joint(signal, overlap)
                for i in range(8):
                    self.assertEqual(
                        sum((w >> i) & 1 for w in worlds), 3 if signal & (1 << i) else 1
                    )
                passed = sum(
                    any((w >> i) & 3 == 3 for i in range(0, 8, 2)) for w in worlds
                )
                has_pair = any((signal >> i) & 3 == 3 for i in range(0, 8, 2))
                self.assertEqual(passed, 4 if overlap else 2 * has_pair)


if __name__ == "__main__":
    unittest.main()
