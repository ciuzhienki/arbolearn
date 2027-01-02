"""Small deterministic checks for the CPU reference. Run with python3 -BS."""

import sys
import unittest
from fractions import Fraction
from math import ceil, floor, fsum, inf, isclose, log, nan, nextafter, sqrt, ulp

import tie
from rmcts import Result, assign, batched, posterior, recursive


class Allocation(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(assign((1, 1), 1, nextafter(0.5, 0)), (1, 0))
        self.assertEqual(assign((1, 1), 1, 0.5), (0, 1))
        self.assertEqual(assign((0, 2, 0, 1), 3, 0), (0, 2, 0, 1))
        self.assertEqual(assign((1, 1), 2**54 + 1, 0.5), (2**53, 2**53 + 1))
        self.assertEqual(assign((10**25, 1), 1, 1 - Fraction(1, 10**26)), (0, 1))

    def test_integrated_allocation(self):
        # Integer weights put every breakpoint on this grid. Checking every tick also tests which side owns each boundary.
        w = (1, 0, 5, 3)
        total = sum(w)
        for draws in range(13):
            accum = [0] * len(w)
            for tick in range(total):
                got = assign(w, draws, Fraction(tick, total))
                self.assertEqual(sum(got), draws)
                for a, count in enumerate(got):
                    left = draws * sum(w[:a])
                    right = left + draws * w[a]
                    self.assertEqual(
                        count,
                        sum(left <= tick + k * total < right for k in range(draws)),
                    )
                    ideal = Fraction(draws * w[a], total)
                    self.assertIn(count, (floor(ideal), ceil(ideal)))
                    accum[a] += count
            self.assertEqual(accum, [draws * v for v in w])


class Posterior(unittest.TestCase):
    def test_binary_and_scale(self):
        self.assertEqual(posterior((3, 3), (1, 3), 2, 0.2), (0.25, 0.75))
        expected = (1 / sqrt(2), 1 - 1 / sqrt(2))
        for q, c in [((1, 0), 1), ((1e200, 0), 1e200), ((0, -1e-200), 1e-200)]:
            p = posterior(q, (1e308, 1e308), 1, c)
            for got, want in zip(p, expected):
                self.assertAlmostEqual(got, want, places=15)
        self.assertEqual(
            posterior((10**25 + 1, 10**25), (1, 1), 1, 1),
            posterior((1, 0), (1, 1), 1, 1),
        )
        self.assertTrue(
            isclose(posterior((1, 0), (1e-300, 1), 1, 1)[0], 1e-150, rel_tol=1e-14)
        )
        self.assertEqual(posterior((1, 0), (1, 1), 1, 1e-200)[1], 5e-201)

    def test_tiny_winner_near_unit_gap(self):
        # At gap / penalty = 1 the winning probability is sqrt(prior).
        # The normalized prior itself is too small to store in binary64.
        weights = (ulp(0.0), 2.0**1022)
        self.assertEqual(posterior((1, 0), weights, 1, 1)[0], 2.0**-1048)
        above = nextafter(1, inf)
        self.assertEqual(posterior((above, 0), weights, 1, 1)[0], (above - 1) / above)
        with self.assertRaisesRegex(ArithmeticError, "binary64"):
            posterior((nextafter(1, 0), 0), weights, 1, 1)

    def test_half_minimum_probability(self):
        # At unit gap the weaker action gets c / (1 + c + sqrt(1 + c*c)).
        # With c = 2^-1074 this is strictly below half the smallest subnormal.
        tiny = ulp(0.0)
        for gap in (1, nextafter(1, inf)):
            with self.assertRaisesRegex(ArithmeticError, "binary64"):
                posterior((gap, 0), (1, 1), 1, tiny)
        self.assertEqual(posterior((nextafter(1, 0), 0), (1, 1), 1, tiny)[1], tiny)

    def test_stationarity_and_objective(self):
        q = (-3, 1, 2, 2)
        prior = (0.4, 0.1, 0.2, 0.3)
        penalty = 0.8 / sqrt(19)
        p = posterior(q, prior, 19, 0.8)
        self.assertAlmostEqual(fsum(p), 1)
        marginal = [v + penalty * w / a for v, w, a in zip(q, prior, p)]
        self.assertLess(max(marginal) - min(marginal), 1e-14)

        def utility(x):
            return fsum(
                a * v - penalty * w * log(w / a) for a, v, w in zip(x, q, prior)
            )

        for i in range(len(q)):
            for j in range(len(q)):
                if i != j:
                    other = list(p)
                    other[i] -= p[i] / 8
                    other[j] += p[i] / 8
                    self.assertGreater(utility(p), utility(other))

    def test_wrong_support_or_range(self):
        for w in ((), (0,), (-1, 1), (nan,), (inf,), (True,)):
            with self.assertRaises(ValueError):
                assign(w, 1, 0)
        for x in (-0.1, 1, nan, inf):
            with self.assertRaises(ValueError):
                assign((1,), 1, x)
        for args in [
            ([1, 2], [0, 1], 2, 1),
            ([1], [1, 2], 2, 1),
            ([1], [1], 0, 1),
            ([nan], [1], 2, 1),
            ([1], [1], True, 1),
            ([1], [1], 2, 0),
        ]:
            with self.assertRaises(ValueError):
                posterior(*args)
        with self.assertRaises(ArithmeticError):
            posterior((1e250, 0), (1, 1), 1, 1e-250)


def game(tree, priors, x=0):
    return {
        "describe": tree.__getitem__,
        "step": lambda s, a: s + (a,),
        "infer": lambda states: [priors[s] for s in states],
        "offset": lambda lane, path: x,
    }


class Traversals(unittest.TestCase):
    def compare(self, roots, n, c=1, *, batch_size=None, **kwargs):
        a, serial = recursive(roots, n, c, **kwargs)
        b, layers = batched(roots, n, c, batch_size=batch_size, **kwargs)
        self.assertEqual(a, b)
        self.assertEqual(serial.batches, (1,) * layers.rows)
        for attr in (
            "terminal_nodes",
            "terminal_credits",
            "edges",
            "max_depth",
            "unused",
        ):
            self.assertEqual(getattr(serial, attr), getattr(layers, attr))
        self.assertEqual(
            layers.rows + layers.terminal_credits + layers.unused, len(roots) * n
        )
        self.assertEqual(layers.rows + layers.terminal_nodes, len(roots) + layers.edges)
        return b, layers

    def test_section_five(self):
        tree = {
            (): (1, None, (0, 1)),
            (0,): (1, 1, ()),
            (1,): (1, None, (0, 1)),
            (1, 0): (1, -3, ()),
            (1, 1): (1, 2, ()),
        }
        priors = {(): ((1, 1), 0), (1,): ((1, 1), 0)}
        (s, t), cost = self.compare([(), (1,)], 1003, **game(tree, priors))
        (child,), _ = self.compare([(1,)], 501, **game(tree, priors))
        self.assertEqual(s.counts, (501, 501))
        self.assertEqual(child.counts, (250, 250))
        self.assertEqual(s.q, (1, child.value))

        # Binary equal-prior optimum for a positive gap in penalty units.
        def weaker(gap):
            return 1 / (1 + gap + sqrt(1 + gap**2))

        loss = weaker(5 * sqrt(500))
        right = 500 * (2 - 5 * loss) / 501
        left_mass = weaker((right - 1) * sqrt(1002))
        value = 1002 * (left_mass + (1 - left_mass) * right) / 1003
        self.assertAlmostEqual(child.policy[0], loss, places=14)
        self.assertAlmostEqual(s.policy[0], left_mass, places=14)
        self.assertAlmostEqual(s.value, value, places=14)
        self.assertEqual((s.action, t.action), (1, 1))
        self.assertEqual(cost.batches, (2, 1))
        self.assertEqual((cost.terminal_nodes, cost.terminal_credits), (5, 2003))

    def test_restrict_twice_and_choose_first_maximum(self):
        tree = {(): (1, None, (2, 0, 3)), (0,): (1, 0, ()), (2,): (1, 0.45, ())}
        cfg = game(tree, {(): ((5, 90, 3, 2), 0)}, 0.2)
        (r,), _ = self.compare([()], 3, sqrt(2), **cfg)
        self.assertEqual(r.counts, (1, 0, 1, 0))
        self.assertEqual(r.q, (0, None, 0.45, None))
        self.assertEqual(r.policy[1::2], (0, 0))
        self.assertAlmostEqual(r.policy[0], 0.5125711148174895)
        self.assertEqual(r.action, 0)
        # Leaving total mass .8 on the hit set changes the effective penalty.
        self.assertLess(posterior((0, 0.45), (5, 3), 2, 0.8 * sqrt(2))[0], 0.5)
        tree[(2,)] = (-1, 0, ())
        prior = {(): ((1, 90, 1, 0), 0.5)}
        (r,), _ = self.compare([()], 3, **game(tree, prior))
        self.assertEqual((r.policy, r.action), ((0.5, 0, 0.5, 0), 0))
        (r,), _ = self.compare([()], 2, **game(tree, prior, 0.5))
        self.assertEqual((r.policy, r.action), ((0, 0, 1, 0), 2))

    def test_leaf_terminal_and_cutoff(self):
        tree = {(): (-1, None, (0, 1)), (0,): (-1, None, (0,)), (1,): (1, 0.75, ())}
        cfg = game(tree, {(): ((1, 1), 0.5), (0,): ((1,), 0.25)})
        (leaf, end), cost = self.compare([(), (1,)], 1, **cfg)
        self.assertEqual(leaf, Result(0.5, (0.5, 0.5), (0, 0), (None, None)))
        self.assertEqual(end, Result(0.75, (), (), ()))
        self.assertIsNone(end.action)
        self.assertEqual(cost.batches, (1,))
        (r,), cost = self.compare([()], 9, max_depth=0, **cfg)
        self.assertEqual(r, leaf)
        self.assertEqual((cost.rows, cost.unused, cost.max_depth), (1, 8, 0))
        (r,), cost = self.compare([()], 9, max_depth=1, **cfg)
        self.assertEqual((r.q, r.counts), ((0.25, -0.75), (4, 4)))
        self.assertEqual((cost.rows, cost.terminal_credits, cost.unused), (2, 4, 3))
        (r,), cost = self.compare([(1,)], 9, max_depth=0, **cfg)
        self.assertEqual((r, cost.calls, cost.terminal_credits), (end, 0, 9))

    def test_duplicate_roots_and_traversal_independent_offsets(self):
        # All paths reach the same state at each depth. Each occurrence has its own budget and offset, even across identical roots.
        cfg = {
            "describe": lambda depth: (1, None, (0, 1)),
            "infer": lambda states: [((1, 1), float(s)) for s in states],
            "step": lambda s, a: s + 1,
            "offset": lambda lane, path: Fraction((lane + sum(path)) % 2, 2),
        }
        roots = [0, 0, 0]
        r, cost = self.compare(roots, 6, **cfg)
        self.assertEqual(cost.batches, (3, 6, 9))
        self.assertEqual((cost.max_depth, cost.unused), (2, 0))
        self.assertEqual([s.counts for s in r], [(3, 2), (2, 3), (3, 2)])
        self.assertEqual(r[0], r[2])
        capped, split = self.compare(roots, 6, batch_size=2, **cfg)
        self.assertEqual(r, capped)
        self.assertEqual(split.batches, (2, 1, 2, 2, 2, 2, 2, 2, 2, 1))

    def test_offsets_belong_to_lane_and_path(self):
        def describe(s):
            player = -1 if s and s[0] else 1
            if len(s) < 2:
                return player, None, (0, 1)
            return player, 2 * s[-1] - 1, ()

        roots, cost = self.compare(
            [(), ()],
            5,
            describe=describe,
            step=lambda s, a: s + (a,),
            offset=lambda lane, path: 0.5 * ((lane + sum(path)) % 2),
            infer=lambda states: [((1, 1), 0)] * len(states),
        )
        self.assertEqual([r.q for r in roots], [(-0.5, -0.5), (0.5, 0.5)])
        self.assertEqual([r.value for r in roots], [-0.4, 0.4])
        self.assertEqual(cost.batches, (2, 4))

    def test_forced_line_and_prior_vote(self):
        (r,), cost = self.compare(
            [0],
            12,
            describe=lambda s: (-1, None, (0,)),
            step=lambda s, a: s + 1,
            infer=lambda states: [((1,), s) for s in states],
            offset=lambda lane, path: 0,
        )
        self.assertAlmostEqual(r.value, 5.5)
        self.assertEqual((cost.calls, cost.edges, cost.max_depth), (12, 11, 11))

    def test_forced_line_recursion_limit(self):
        cfg = {
            "describe": lambda s: (1, None, (0,)),
            "step": lambda s, a: s + 1,
            "infer": lambda states: [((1,), s) for s in states],
            "offset": lambda lane, path: 0,
        }
        original = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(128)
            with self.assertRaises(RecursionError):
                recursive([0], 160, 1, **cfg)
            (root,), cost = batched([0], 160, 1, **cfg)
        finally:
            sys.setrecursionlimit(original)
        self.assertAlmostEqual(root.value, 79.5)
        self.assertEqual((cost.rows, cost.calls, cost.max_depth), (160, 160, 159))
        (cutoff,), clipped = self.compare([0], 160, 1, max_depth=7, **cfg)
        self.assertEqual((clipped.rows, clipped.unused), (8, 152))
        self.assertEqual(cutoff.counts, (159,))

    def test_minimax_tie(self):
        gap, p = tie.check(10**12)
        self.assertLess(gap, 4e-7)
        self.assertAlmostEqual(p, tie.LIMIT, delta=5e-8)
        self.assertGreater(p, 0.65)

    def test_invalid_inputs(self):
        base = game({(): (1, None, (0,))}, {(): ((1,), 1)})
        for search in (recursive, batched):
            for change in [
                {"describe": lambda s: (0, None, (0,))},
                {"describe": lambda s: (1, None, (0, 0))},
                {"describe": lambda s: (1, None, ())},
                {"describe": lambda s: (1, None, (1,))},
                {"describe": lambda s: (1, inf, ())},
                {"infer": lambda states: []},
                {"infer": lambda states: [((0, 1), 0)]},
                {"infer": lambda states: [((1, nan), 0)]},
                {"infer": lambda states: [((1,), inf)]},
                {"max_depth": -1},
            ]:
                with self.assertRaises(ValueError):
                    search([()], 1, 1, **(base | change))
            for n, c in [(0, 1), (-1, 1), (1.5, 1), (1, -1), (1, nan)]:
                with self.assertRaises(ValueError):
                    search([()], n, c, **base)
        with self.assertRaises(ValueError):
            batched([()], 1, 1, batch_size=0, **base)
        with self.assertRaises(ArithmeticError):
            batched(
                [()], 1, 1, **game({(): (1, None, (0, 1))}, {(): ((1e300, 1e-300), 0)})
            )


if __name__ == "__main__":
    unittest.main()
