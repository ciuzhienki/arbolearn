"""Exact examples for frozen batches, node weights, and the training target."""

import unittest
from itertools import product
from math import exp, fsum, log
from random import Random

from pmcts import pmcts


class Coins:
    def __init__(self, *values):
        self.values = iter(values)

    def random(self):
        return next(self.values)


class Bandit:
    def __init__(self, prior=(1, 1)):
        self.prior = prior

    def predict(self, state):
        return self.prior, 0

    def step(self, state, action, rng):
        return int(action == 0), 0, None


class Absorbing:
    def predict(self, state):
        return ((1, 8) if state == 0 else (1,)), 0

    def step(self, state, action, rng):
        return int(state == 0 and action == 0) / 4, 1, 1


def force(actions, n):
    # Each round mentioning a root action adds exactly one edge to its chain.
    depth = [0, 0]
    draws = []
    for i in range(0, len(actions), n):
        row = actions[i : i + n]
        for a in row:
            draws.append(0 if a == 0 else 0.99)
            draws.extend([0] * depth[a])
        for a in set(row):
            depth[a] += 1
    return pmcts(
        Absorbing(), 0, particles=n, iterations=len(actions) // n, rng=Coins(*draws)
    )


def search(model, n, *coins, rounds=1, beta=3, **kwargs):
    return pmcts(
        model,
        0,
        particles=n,
        iterations=rounds,
        rng=Coins(*coins),
        c_visit=1,
        c_scale=log(beta) / 2,
        trace=True,
        **kwargs,
    )


class Paths(unittest.TestCase):
    def test_equal_coverage_and_calls_do_not_imply_equal_decisions(self):
        for n, history, selections, nodes, action in (
            (1, 35, 1260, 71, 0),
            (10, 7, 280, 15, 1),
        ):
            r = force((0, 1) * 35, n)
            self.assertEqual(r.cost, (70, 71, selections, nodes))
            self.assertEqual(r.q, (0.25, 0))
            self.assertEqual(r.action, action)
            self.assertAlmostEqual(
                r.acting[0] / r.acting[1], exp((50 + history) / 40) / 8
            )

    def test_first_hit_and_no_competitor_probabilities(self):
        def proposal(p):
            return 1 / (1 + (p[1] / p[0]) ** (2 / 3))

        for u, expected in ((0.199, 0), (0.201, 1)):
            first = pmcts(Absorbing(), 0, particles=1, iterations=1, rng=Coins(u))
            self.assertEqual(first.action, expected)
        miss = 0.8**10
        sole = 0.2**10
        for t in range(1, 7):
            low = force((1,) * (10 * t), 10)
            high = force((0,) * (10 * t), 10)
            self.assertEqual(low.q, (None, 0))
            self.assertEqual(high.q, (0.25, None))
            self.assertAlmostEqual(proposal(low.policy), 0.2)
            p = proposal(high.policy)
            self.assertAlmostEqual(p, 1 / (1 + 4 * exp(-(50 + t) / (60 * (1 + t)))))
            self.assertLess(p, 0.28)
            miss *= (1 - proposal(low.policy)) ** 10
            sole *= p**10
        self.assertAlmostEqual(miss / (0.8**70), 1)
        self.assertAlmostEqual(sole / 6.25585481529e-45, 1)

    def test_repetitions_count_once_for_information_and_always_for_cost(self):
        for mode, estimate, ess, merged, mass in (
            ("simple", 1 / 2, 4, 2, 4),
            ("sis", 1 / 2, 4, 2, 2),
            ("pmcts", 3 / 4, 3.2, 1.6, 1.6),
        ):
            r = search(Bandit(), 4, 0, 0, 0.6, 0.6, mode=mode)
            self.assertEqual((r.cost.transitions, r.cost.predictions), (4, 1))
            self.assertEqual(r.cost.nodes, 3)
            b = r.rounds[0]
            self.assertEqual((b.distinct, b.roots, b.depth), (2, 2, 1))
            self.assertAlmostEqual(b.root.estimate, estimate)
            self.assertAlmostEqual(b.root.particle_ess, ess)
            self.assertAlmostEqual(b.root.ess, merged)
            self.assertAlmostEqual(b.root.mass, mass)
            self.assertAlmostEqual(b.root.value, mass * estimate / (mass + 1))
            self.assertEqual(r.q, (1, 0))
            self.assertEqual(r.action, 0)
            if mode != "simple":
                self.assertAlmostEqual(r.value, 0.75)

    def test_completed_policy_and_play_use_different_support(self):
        # Visited Q = 1, unseen Q = (0 + 1) / 2. Weights before masking are 4 and 20.
        r = search(Bandit((1, 10, 0)), 1, 0, beta=4)
        self.assertEqual(r.q, (1, None, None))
        self.assertAlmostEqual(r.policy[0], 1 / 6)
        self.assertEqual(r.policy[2], 0)
        self.assertEqual((r.acting, r.action, r.value), ((1, 0, 0), 0, 1))

    def test_terminal_and_frontier_are_decided_on_the_frozen_tree(self):
        r = search(Bandit(), 2, 0.9, 0.9, 0.9, 0, rounds=2)
        self.assertEqual((r.cost.transitions, r.cost.predictions), (3, 1))
        self.assertEqual(r.rounds[1].transitions, 1)
        # Only the new frontier gets d = (3/4) / (1/2). The old terminal keeps d = 1.
        self.assertAlmostEqual(r.rounds[1].root.estimate, 3 / 5)
        self.assertAlmostEqual(r.trace[1].paths[(1,)].log_correction, 0)
        self.assertAlmostEqual(exp(r.trace[1].paths[(0,)].log_correction), 1.5)

    def test_product_of_ratios_and_node_normalization(self):
        class Twice:
            def predict(self, state):
                return ((9, 1) if state == 0 else (4, 1)), 0

            def step(self, state, action, rng):
                # All actions share a successor. Their histories must remain distinct.
                return int(state == 1 and action == 0), 0.5, state + 1

        for mode, gain in (("sis", 2 / 3), ("pmcts", 4 / 5)):
            r = search(
                Twice(),
                4,
                0,
                0,
                0.9,
                0.9,
                0,
                0,
                0,
                0.8,
                0.9,
                0,
                0.9,
                0.8,
                mode=mode,
                rounds=2,
                eta=2,
                beta=2,
            )
            self.assertEqual((r.cost.transitions, r.cost.predictions), (8, 9))
            self.assertEqual(r.cost.nodes, 7)
            self.assertEqual(r.rounds[1].depth, 2)
            for i, j in product(range(2), repeat=2):
                row = r.trace[1].paths[(i, j)]
                ratio = (1.2, 0.4)[i] * (1.2, 0.6)[j]
                self.assertAlmostEqual(exp(row.log_weight), ratio)
                factor = (10 / 9, 5 / 9)[j] if mode == "pmcts" else 1
                self.assertAlmostEqual(exp(row.log_correction), factor)
            for i in range(2):
                self.assertAlmostEqual(r.trace[1].updates[(i,)].estimate, gain)
            self.assertAlmostEqual(r.rounds[1].root.estimate, gain / 2)

    def test_single_particle_agrees_only_under_matched_selection(self):
        options = {"particles": 1, "iterations": 4, "eta": 1}
        a = pmcts(Bandit(), 0, rng=Random(8), mode="simple", **options)
        b = pmcts(Bandit(), 0, rng=Random(8), **options)
        self.assertEqual(a, b)
        # With eta = 2 the probability of drawing the good path falls from .9 to .75.
        self.assertEqual(search(Bandit((9, 1)), 1, 0.8, mode="simple").action, 0)
        self.assertEqual(search(Bandit((9, 1)), 1, 0.8, eta=2).action, 1)

    def test_exact_bias_under_a_fixed_pre_batch_policy(self):
        averages, masses, sums = [], [], []
        for coins in product((0, 0.9), repeat=2):
            p = (3 / 4) ** coins.count(0) * (1 / 4) ** coins.count(0.9)
            r = search(Bandit((9, 1)), 2, *coins, mode="sis", eta=2)
            x = r.rounds[0].root
            averages.append(p * x.estimate)
            masses.append(p * x.ess)
            sums.append(p * x.ess * x.estimate)
        self.assertAlmostEqual(fsum(averages), 27 / 32)
        self.assertAlmostEqual(fsum(sums) / fsum(masses), 81 / 98)

    def test_finite_equal_weights_survive_extreme_common_scales(self):
        # A common prior multiplier cancels. Center before dividing by temperature.
        r = search(Bandit((1e308, 1e308)), 2, 0.3, 0.8, eta=1e-320)
        self.assertAlmostEqual(r.rounds[0].root.estimate, 0.75)
        self.assertAlmostEqual(r.value, 0.75)

    def test_stochastic_duplicate_and_unsupported_inputs(self):
        class Chance(Bandit):
            def step(self, state, action, rng):
                return rng.random(), 0, None

        with self.assertRaisesRegex(ValueError, "deterministic"):
            search(Chance(), 2, 0, 0, model_rng=Coins(1, 0))
        for prior in ((), (0, 0), (-1, 1), (1, float("inf")), (float("nan"),)):
            with self.assertRaises(ValueError):
                search(Bandit(prior), 1, 0)
        for option in ({"eta": 0}, {"mode": "other"}, {"eta": float("nan")}):
            with self.assertRaises(ValueError):
                search(Bandit(), 1, 0, **option)
        for u in (-1, 1, float("nan")):
            with self.assertRaises(ValueError):
                search(Bandit(), 1, u)
        for n in (True, 0, 1.5):
            with self.assertRaises(ValueError):
                search(Bandit(), n)


if __name__ == "__main__":
    unittest.main()
