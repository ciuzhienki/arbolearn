"""Run small analytic graph checks with python3 -BS test_reference.py."""

import unittest
from copy import deepcopy
from decimal import Context, Decimal, localcontext
from math import exp, fsum, inf, log, nan, nextafter, sqrt, ulp
from sys import float_info

from reference import solve

RULES = ("prior", "max", "forward", "reverse")


def menu(q, p=(1, 1), t=1):
    n = len(q)
    return {
        "levels": [0, 1, 2],
        "states": [(0, 0, t, n), (0, 1, 1, n)],
        "actions": [(x, i) for i, x in enumerate(p, 1)],
        "outcomes": [(1, x, 0, 1) for x in q],
    }


def diamond(split=False):
    # Two results with different rewards and signs share a continuation.
    end = 3 if split else 2
    branches = [(1, 1, 1, 1), (3, -2, -0.5, end - 1), (1, -1.5, 1, end)]
    return {
        "levels": [0, 1, end, end + 1],
        "states": [(0, 0, 1, 2)]
        + [(2, 0.25, 1, 2 + 2 * i) for i in range(1, end)]
        + [(3, 1, 1, 2 * end)],
        "actions": [(1, 2)] + [(3 if i % 2 else 1, i) for i in range(3, 2 * end + 2)],
        "outcomes": branches + [(1, 1, 1, end), (1, 3, -1, end)] * (end - 1),
    }


class Evidence(unittest.TestCase):
    def test_shared_child_keeps_both_conditional_masses(self):
        g = diamond()
        original = deepcopy(g)
        self.assertEqual(
            solve(g, "prior"),
            {
                "values": [99 / 128, 5 / 4, 3],
                "q": [-45 / 32, 3 / 2, 4, 0],
                "policy": [0.25, 0.75, 0.25, 0.75],
                "best": [1, 0, -1],
                "mode": [1, 1, -1],
            },
        )
        for rule in RULES:
            a = solve(g, rule)
            b = solve(diamond(True), rule)
            for field, data in a.items():
                self.assertEqual(data[:2], b[field][:2])
            a["values"].clear()
            self.assertEqual(solve(g, rule)["values"][:2], b["values"][:2])
        self.assertEqual(g, original)

    def test_minimax_and_repeated_turn(self):
        g = {
            "levels": [0, 1, 2, 3],
            "states": [(0, 0, 1, 2), (0, 0, 1, 4), (0, 1, 1, 4)],
            "actions": [(1, i) for i in range(1, 5)],
            "outcomes": [(1, 1, 0, 2), (1, 0, -1, 1), (1, 2, 0, 2), (1, -3, 0, 2)],
        }
        self.assertEqual(solve(g, "max")["q"], [1, -2, 2, -3])
        g["outcomes"][1] = (1, 0, 1, 1)
        self.assertEqual(solve(g, "max")["q"], [1, 2, 2, -3])
        g["states"][1] = (7, 1, 1, 4)
        self.assertEqual(solve(g, "max")["values"], [7, 7, 0])

    def test_multiple_roots_first_tie_and_empty_leaf_menu(self):
        g = menu([4, 4], (1, 3))
        g["states"].insert(0, (2, 1, 1, 0))
        g["levels"] = [0, 2, 3]
        g["outcomes"] = [(1, 4, 0, 2)] * 2
        for rule in RULES:
            row = solve(g, rule)
            self.assertEqual(row["values"], [2, 4, 0])
            self.assertEqual(row["best"], [-1, 0, -1])
            self.assertEqual(row["mode"], [-1, 0 if rule == "max" else 1, -1])

    def test_a_conditional_law_need_not_be_an_independent_draw(self):
        g = menu([0, 1])
        g["outcomes"] = [(1, -1, 0, 1), (3, 1, 0, 1)] * 2
        g["actions"] = [(1, 2), (1, 4)]
        row = solve(g, "prior")
        self.assertEqual(row["q"], [0.5, 0.5])
        self.assertEqual(set(row), {"values", "policy", "best", "mode", "q"})

        matched = [(-1, -1), (1, 1), (1, 1), (1, 1)]
        opposite = [(-1, 1), (1, -1), (1, 1), (1, 1)]
        for samples in (matched, opposite):
            self.assertEqual([sum(xs) / 4 for xs in zip(*samples)], row["q"])
        self.assertEqual([s.count((-1, -1)) for s in (matched, opposite)], [1, 0])

    def test_residual_bounds_on_the_fixed_graph(self):
        hard = diamond()
        hard["states"][1] = (2, 0, 1, 4)
        exact = solve(hard, "max")
        for rule in RULES:
            row = solve(diamond(), rule)
            # Both outcomes of the first action use the child. The other action goes straight to the boundary.
            child_error = abs(row["values"][1] - 4)
            radius = (1 + 3 * 0.5) * child_error / 4
            self.assertGreater(row["q"][1], row["q"][0] + radius)
            self.assertEqual(row["best"][0], exact["best"][0])
            bound = abs(row["values"][0] - max(row["q"][:2])) + radius
            self.assertLessEqual(abs(row["values"][0] - exact["values"][0]), bound)

    def test_no_credit_for_omitted_actions(self):
        reduced = menu([0, 0.45], (0.5, 0.3))
        row = solve(reduced, "reverse")
        self.assertAlmostEqual(row["policy"][0], 0.5125711148174895)
        self.assertEqual((row["best"][0], row["mode"][0]), (1, 0))
        self.assertEqual(
            solve(menu([0, 0.45, 5], (0.5, 0.3, 0.2)), "max")["best"][0], 2
        )


class Posterior(unittest.TestCase):
    def test_binary_reference_and_marginals(self):
        g = menu([0, 1])
        self.assertAlmostEqual(
            solve(g, "forward")["values"][0], 1 / (1 + exp(-1)), places=15
        )
        self.assertAlmostEqual(solve(g, "reverse")["values"][0], sqrt(0.5), places=15)
        q, p, t = [-1, 0, 3], [0.5, 0.125, 0.375], 0.75
        for rule in ("forward", "reverse"):
            pi = solve(menu(q, p, t), rule)["policy"]
            self.assertEqual(fsum(pi), 1.0)
            marginal = [
                x - t * log(y / z) if rule == "forward" else x + t * z / y
                for x, y, z in zip(q, pi, p)
            ]
            self.assertLess(max(marginal) - min(marginal), 2e-15)
            loss = max(q) - fsum(x * y for x, y in zip(pi, q))
            if rule == "reverse":
                z = p[-1] / pi[-1]
                self.assertAlmostEqual(loss, t * (1 - z), places=14)
                self.assertLessEqual(loss, t * (1 - p[-1]))
            else:
                self.assertLessEqual(loss, -t * log(p[-1]))
            self.assertEqual(
                pi,
                solve(menu([4 * x + 1 for x in q], [8 * x for x in p], 4 * t), rule)[
                    "policy"
                ],
            )

    def test_propagating_a_penalty_would_reverse_the_greedy_choice(self):
        g = {
            "levels": [0, 1, 2, 3],
            "states": [(0, 0, 1, 2), (0, 0, 1, 4), (0, 1, 1, 4)],
            "actions": [(1, i) for i in range(1, 5)],
            "outcomes": [(1, 0.68, 0, 2), (1, 0, 1, 1), (1, 0, 0, 2), (1, 1, 0, 2)],
        }
        for rule in ("forward", "reverse"):
            result = solve(g, rule)
            tail = result["policy"][2:]
            charge = fsum(
                x * log(2 * x) if rule == "forward" else -0.5 * log(2 * x) for x in tail
            )
            self.assertLess(tail[1] - charge, 0.68)
            self.assertGreater(tail[1], 0.68)
            self.assertEqual(result["q"][1], tail[1])
            self.assertEqual(result["best"][0], 1)

    def test_rmcts_fixed_credits(self):
        g = {
            "levels": [0, 1, 2, 3],
            "states": [
                (0, 1 / 1003, 1 / sqrt(1002), 2),
                (0, 1 / 501, 1 / sqrt(500), 4),
                (0, 1, 1, 4),
            ],
            "actions": [(1, i) for i in range(1, 5)],
            "outcomes": [(1, 1, 0, 2), (1, 0, 1, 1), (1, -3, 0, 2), (1, 2, 0, 2)],
        }

        def loss(gap):
            return 1 / (1 + gap + sqrt(1 + gap * gap))

        child = 500 * (2 - 5 * loss(5 * sqrt(500))) / 501
        p = loss((child - 1) * sqrt(1002))
        row = solve(g, "reverse")
        self.assertAlmostEqual(row["q"][1], child, places=14)
        self.assertAlmostEqual(row["policy"][0], p, places=14)
        self.assertAlmostEqual(
            row["values"][0], 1002 * (p + (1 - p) * child) / 1003, places=14
        )

    def test_tiny_priors_and_rounding_boundary(self):
        tiny = ulp(0.0)
        self.assertEqual(
            solve(menu([0, 2], (1, tiny)), "reverse")["policy"], [0.5, 0.5]
        )
        row = solve(menu([0, 750], (1, tiny)), "forward")
        self.assertGreater(row["policy"][0], 0.003)
        self.assertLess(row["policy"][0], 0.004)
        g = menu([0, 1], t=tiny)
        self.assertEqual(solve(g, "forward")["policy"], [0, 1])
        with self.assertRaises(ArithmeticError):
            solve(g, "reverse")
        self.assertEqual(
            solve(menu([0, nextafter(1.0, 0.0)], t=tiny), "reverse")["policy"],
            [tiny, 1.0],
        )

    def test_smallest_winning_prior_crosses_the_unit_gap(self):
        tiny = ulp(0.0)
        for q in (1.0, nextafter(1.0, 2.0), 1.6):
            # Independent quadratic solution for the winning probability.
            with localcontext(Context(prec=380)):
                d, u = Decimal(q), Decimal(tiny)
                p = u / (1 + u)
                x = (d - 1 + ((d - 1) ** 2 + 4 * d * p).sqrt()) / (2 * d)
                expected = [float(x), float(1 - x)]
            result = solve(menu([q, 0], (tiny, 1)), "reverse")
            self.assertEqual(result["policy"], expected)
            self.assertEqual((result["best"][0], result["mode"][0]), (0, 1))

    def test_no_intermediate_overflow(self):
        high = float_info.max
        g = menu([-high, high], (high, high))
        self.assertEqual(solve(g, "prior")["values"][0], 0)
        self.assertEqual(solve(g, "forward")["policy"], [0, 1])
        self.assertGreater(solve(g, "reverse")["policy"][0], 0)


class Validation(unittest.TestCase):
    def test_reject_missing_fields_unclaimed_rows_and_wrong_types(self):
        g = diamond()
        for overrides in (
            {"levels": [0, 2, 2, 3]},
            {"levels": [0, 2]},
            {"levels": [0, 3]},
            {"levels": [0, True, 2, 3]},
            {"states": g["states"] + [(1, 1, 1, 4)]},
            {"actions": g["actions"] + [(1, 5)]},
            {"outcomes": g["outcomes"] + [(1, 0, 0, 2)]},
            {"states": [()]},
            {"levels": None},
            {"outcomes": None},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                solve(g | overrides, "prior")
        with self.assertRaises(ValueError):
            solve({}, "prior")
        with self.assertRaises(ValueError):
            solve(g, "unknown")

    def test_reject_malformed_graph_even_under_max(self):
        bad = {
            "states": [
                (nan, 0, 1, 2),
                (0, -1, 1, 2),
                (0, 1.1, 1, 2),
                (0, 0, 0, 2),
                (0, 0, 1, 0),
                (0, 0, 1, 5),
            ],
            "actions": [(0, 2), (-1, 2), (1, 0), (1, 3.0), (inf, 2)],
            "outcomes": [
                (1, 0, 0, 1),
                (1, 0, 2, 1),
                (1, 0, -2, 1),
                (1, 0, 1, 0),
                (1, 0, 1, 3),
                (0, 0, 1, 1),
                (1, True, 1, 1),
            ],
        }
        for field, rows in bad.items():
            for row in rows:
                g = diamond()
                g[field][0] = row
                with self.subTest(field=field, row=row), self.assertRaises(ValueError):
                    solve(g, "max")

    def test_reject_lost_input_support_and_overflow(self):
        g = diamond()
        g["outcomes"][0] = (ulp(0.0), 1, 1, 1)
        for broken in (g, menu([1, 2], (ulp(0.0), 2))):
            with self.assertRaises(ArithmeticError):
                solve(broken, "max")
        large = menu([float_info.max, 0])
        large["outcomes"][0] = (1, float_info.max, 1, 1)
        large["states"][1] = (float_info.max, 1, 1, 2)
        with self.assertRaises(OverflowError):
            solve(large, "prior")


if __name__ == "__main__":
    unittest.main()
