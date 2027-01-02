"""Small analytic and exhaustive checks for the CPU search reference."""

import math
import random
import unittest
from fractions import Fraction
from itertools import product

from twice import Model, rl_smc, smcts, tsmcts

LOG2 = math.log(2)
BINARY = {"search_beta": LOG2, "root_beta": LOG2}


class Tape:
    def __init__(self, *values):
        self.values = iter(values)

    def random(self):
        return next(self.values)


def hand_model():
    def predict(s):
        return (0.5, 0.5), 0.0

    def step(s, a, _):
        return ((0, 1), (0, 2), (1, 0))[s][a], 1.0, a + 1

    return Model(predict, step)


def pick(weights, i):
    """Interior point in the requested atom and its exact probability."""
    p = Fraction(weights[i], sum(weights))
    return float((1 - p / 2) if i else p / 2), p


class Search(unittest.TestCase):
    def close(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            if b is None:
                self.assertIsNone(a)
            else:
                self.assertAlmostEqual(a, float(b), places=12)

    def test_exhaustive_resampling(self):
        # Exhaust every pair of proposals and every pair of parent choices twice.
        mass = Fraction()
        for bits in product((0, 1), repeat=8):
            aa, first, bb, last = bits[:2], bits[2:4], bits[4:6], bits[6:]
            samples = [(x + 0.5) / 2 for x in aa]
            probability = Fraction(1, 16)
            for i in first:
                u, p = pick([2**a for a in aa], i)
                probability *= p
                samples.append(u)
            samples.extend((x + 0.5) / 2 for x in bb)
            ratios, returns = [], []
            for i, b in zip(first, bb, strict=True):
                rewards = (1, 0) if aa[i] else (0, 2)
                ratios.append(Fraction(2 ** rewards[b], sum(2**r for r in rewards)))
                returns.append(aa[i] + rewards[b])
            for i in last:
                u, p = pick(ratios, i)
                probability *= p
                samples.append(u)
            mass += probability

            # Direct enumeration, retaining the first-step estimate if that identity died.
            means = []
            for i in range(2):
                family = [j for j in range(2) if first[j] == i]
                terminal = (
                    sum(ratios[j] * returns[j] for j in family)
                    / sum(ratios[j] for j in family)
                    if family
                    else Fraction(aa[i])
                )
                means.append((aa[i] + terminal) / 2)
            q = [
                sum(v for a, v in zip(aa, means, strict=True) if a == k) / aa.count(k)
                if k in aa
                else None
                for k in range(2)
            ]
            scores = [2 ** float(v) if v is not None else 0 for v in q]
            args = dict(particles=2, depth=2, period=1, trace=True, **BINARY)
            result = smcts(hand_model(), 0, rng=Tape(*samples), **args)
            self.close(result.q, q)
            self.close(result.policy, [w / sum(scores) for w in scores])
            self.close(result.trace[-1].estimates, means)
            self.assertEqual(result.trace[-1].origins, first)
            self.assertEqual(result.trace[-1].parents, last)
            self.assertEqual(
                result.trace[-1].next_origins, tuple(first[i] for i in last)
            )
            pure = rl_smc(hand_model(), 0, rng=Tape(*samples), **args)
            law = [aa[first[i]] for i in last]
            self.close(pure.policy, [law.count(k) / 2 for k in range(2)])
            self.assertEqual(pure.value, sum(returns[i] for i in last) / 2)
        self.assertEqual(mass, 1)

    def test_normalized_marginal(self):
        # With one path through each leaf, summing both conditional ratios recovers the first improved policy.
        tape = (0.1, 0.1, 0.9, 0.9, 0.1, 0.9, 0.1, 0.9)
        for correction, expected in [
            ("normalized", (1 / 3, 2 / 3)),
            ("unnormalized", (5 / 11, 6 / 11)),
        ]:
            r = rl_smc(
                hand_model(),
                0,
                particles=4,
                depth=2,
                period=3,
                correction=correction,
                rng=Tape(*tape),
                **BINARY,
            )
            self.close(r.policy, expected)

    def test_nonuniform_prior_once(self):
        # Propose each root in exact proportion to its prior. A second copy of that prior would give the wrong odds.
        model = Model(lambda _: ((0.25, 0.75), 0), lambda _s, a, _rng: (a, 0, None))
        for method in (smcts, rl_smc):
            x = method(
                model,
                None,
                particles=4,
                depth=1,
                rng=Tape(0, 0.25, 0.5, 0.75),
                trace=True,
                **BINARY,
            )
            self.close(x.policy, (1 / 7, 6 / 7))
            self.assertEqual(x.trace[0].actions, (0, 1, 1, 1))
            self.close(x.trace[0].log_weights, [math.log(r / 7) for r in (4, 8, 8, 8)])
            self.assertAlmostEqual(x.value, 6 / 7)

    def test_statewise_shift(self):
        # Every second-stage policy is forced. Only the unnormalized correction can tilt the first marginal.
        def predict(root):
            return ((0.5, 0.5) if root is None else (1,), 0)

        def step(root, a, _):
            return (0, 1, a) if root is None else (2 * root, 1, root)

        for correction, expected in [
            ("normalized", (0.5, 0.5)),
            ("unnormalized", (0.2, 0.8)),
        ]:
            x = rl_smc(
                Model(predict, step),
                None,
                particles=2,
                depth=2,
                correction=correction,
                rng=Tape(0, 0.5, 0, 0),
                **BINARY,
            )
            self.close(x.policy, expected)

    def test_carry_and_freeze(self):
        # Duplicate identity one at step two. Its two children diverge, then continue without sharing prefixes.
        def predict(s):
            return ((0.5, 0.5) if s in (0, 2) else (1.0,)), 0

        def step(s, a, _):
            return (0, 0, 2 + 2 * a, 1)[s], 1, s + 1

        tape = Tape(0.2, 0.8, 0, 0, 0.8, 0.8, 0.2, 0.8, 0, 0, 0.1, 0.9)
        r = smcts(
            Model(predict, step),
            0,
            particles=2,
            depth=4,
            period=2,
            rng=tape,
            trace=True,
            **BINARY,
        )
        self.assertEqual(r.trace[1].parents, (1, 1))
        self.assertEqual(r.trace[2].parents, (0, 1))
        self.assertEqual(r.trace[2].next_origins, (1, 1))
        self.assertEqual(r.trace[3].prefix, (3, 5))
        self.close(r.trace[3].log_weights, [math.log(0.4), math.log(1.6)])
        self.close(r.q, (0, (3.6 + 4.6) / 4))
        self.assertEqual(r.depths[1].after_ids, 1)
        self.assertEqual(r.depths[1].after_actions, 1)
        self.assertAlmostEqual(r.depths[2].ess, 25 / 17)
        self.assertGreater(r.policy[0], 0)

    def test_discount_and_terminal_padding(self):
        model = Model(
            lambda s: ((1.0,), (0, 12, 20, 0, 0)[s]),
            lambda s, _a, _rng: ((2, 4, 8, 0)[s], (0.5, 0.25, 0, 0)[s], s + 1),
        )
        r = smcts(model, 0, rng=random.Random(1), particles=1, depth=4, trace=True)
        self.assertEqual([x.prefix[0] for x in r.trace], [2, 4, 5, 5])
        self.assertEqual([x.returns[0] for x in r.trace], [8, 6.5, 5, 5])
        self.assertEqual(r.value, 6.125)
        self.assertEqual(r.cost.transitions, 4)

    def test_constant_values_and_repeated_actions(self):
        model = Model(
            lambda _: ((0.3, 0.7), 0),
            lambda _s, _a, rng: (8 * rng.random(), 0, None),
        )
        result = smcts(
            model,
            None,
            particles=3,
            depth=1,
            correction="unnormalized",
            rng=Tape(0.1, 0.2, 0.9),
            model_rng=Tape(0.125, 0.875, 0.5),
        )
        self.close(result.q, (4, 4))
        self.close(result.policy, (0.3, 0.7))
        self.assertEqual(result.depths[0].before_actions, 2)
        self.assertEqual(result.depths[0].before_ids, 3)

    def test_new_root_samples_and_full_readout(self):
        def step(root, _, rng):
            return (20 * rng.random() - 10, 0.25, False) if root else (8, 0, False)

        model = Model(lambda root: ((0.25,) * 4 if root else (1,), 999), step)
        r = tsmcts(
            model,
            True,
            candidates=4,
            particles=4,
            depth=2,
            rng=random.Random(3),
            gumbels=(0,) * 4,
            model_rng=Tape(0.8, 0.75, 0.7, 0.65, 0.2, 0.45),
            **BINARY,
        )
        self.assertEqual(r.cost.model_draws, 6)
        self.assertEqual(r.rounds[0].active, (0, 1, 2, 3))
        self.assertEqual(r.rounds[1].active, (0, 1))
        self.assertEqual(r.rounds[1].counts, (3, 3))
        self.assertEqual(r.rounds[1].survivors, (1,))
        self.close(r.q, (0, 3, 6, 5))
        self.close(r.policy, (1 / 105, 8 / 105, 64 / 105, 32 / 105))
        self.assertEqual(r.action, 2)
        self.assertAlmostEqual(r.value, 568 / 105)

    def test_active_set_cannot_revive(self):
        model = Model(
            lambda root: ((0.125,) * 8 if root else (1,), 0),
            lambda root, _a, rng: (rng.random(), 0, False) if root else (0, 0, False),
        )
        draws = (0.8,) * 4 + (0.7,) * 4 + (0,) * 6
        r = tsmcts(
            model,
            True,
            candidates=8,
            particles=8,
            depth=3,
            rng=random.Random(2),
            model_rng=Tape(*draws),
            gumbels=(0,) * 8,
        )
        self.assertEqual(
            [row.active for row in r.rounds], [tuple(range(8)), tuple(range(4)), (0, 1)]
        )
        self.assertEqual(r.action, 4)

    def test_noise_only_for_selection(self):
        prior = (0.1, 0.2, 0.3, 0.4, 0)
        model = Model(lambda _: (prior, 0), lambda _s, _a, _rng: (0, 0, None))
        r = tsmcts(
            model,
            None,
            particles=4,
            depth=2,
            candidates=4,
            rng=random.Random(1),
            gumbels=(100, 20, 0, 0, 300),
        )
        self.assertEqual(r.rounds[0].survivors, (0, 1))
        self.close(r.policy, prior)
        self.assertEqual(r.action, 3)
        self.assertEqual(r.cost.extra_steps, 24)

    def test_missing_rare_action(self):
        model = Model(
            lambda root: ((0.249,) * 4 + (0.004,) if root else (1,), 0),
            lambda root, a, _rng: (int(root and a == 4), 0, False),
        )
        args = {"candidates": 4, "particles": 4, "depth": 2}
        missed = tsmcts(model, True, rng=random.Random(7), gumbels=(0,) * 5, **args)
        found = tsmcts(
            model, True, rng=random.Random(7), gumbels=(0,) * 4 + (10,), **args
        )
        self.assertIsNone(missed.q[4])
        self.assertEqual(missed.policy[4], 0)
        self.assertEqual(found.action, 4)
        self.assertEqual(found.cost.transitions, missed.cost.transitions)

    def test_extreme_gap_does_not_erase_a_group(self):
        model = Model(
            lambda _: ((0.5, 0.5), 0), lambda _s, a, _rng: (a * 1000, 0, None)
        )
        r = smcts(model, None, particles=2, depth=1, rng=Tape(0.1, 0.9))
        self.assertEqual(r.depths[0].ess, 1)
        self.close(r.q, (0, 1000))
        self.close(r.policy, (0, 1))

    def test_equal_budget_and_actual_calls(self):
        for mode, budget, width in (("normalized", 390, 13), ("unnormalized", 70, 14)):
            for method in (tsmcts, smcts, rl_smc):
                calls = []

                def predict(s, calls=calls):
                    calls.append(("predict", s))
                    return (1 / 6,) * 6, 0

                def step(s, _a, rng, calls=calls):
                    calls.append(("step", s))
                    return rng.random(), 0.9, s + 1

                options = (
                    {"particles": 8, "depth": 8, "candidates": 4}
                    if method == tsmcts
                    else {"particles": width, "depth": 5}
                )
                r = method(
                    Model(predict, step),
                    0,
                    correction=mode,
                    period=2,
                    rng=random.Random(42),
                    **options,
                )
                self.assertEqual(r.cost.transitions, budget)
                self.assertEqual(r.cost.predictions, budget + 1)
                self.assertEqual(r.cost.model_draws, budget)
                self.assertEqual(r.cost.max_path, 5)
                self.assertEqual(len(calls), 2 * budget + 1)
                self.assertEqual(max(s for _, s in calls), 5)
                self.assertEqual(
                    [k for k, _ in calls], ["predict"] + ["step", "predict"] * budget
                )
                if method == tsmcts:
                    self.assertEqual((r.cost.root_steps, r.cost.mutations), (6, 64))
                    self.assertEqual(
                        (r.cost.selections, r.cost.parent_draws, r.cost.noise_draws),
                        (12, 32, 6),
                    )
                    self.assertEqual([x.particles for x in r.rounds], [2, 4])
                else:
                    self.assertEqual(
                        (r.cost.root_steps, r.cost.mutations), (0, width * 5)
                    )
                    self.assertEqual(
                        (r.cost.selections, r.cost.parent_draws, r.cost.noise_draws),
                        (2, 2 * width, 0),
                    )

    def test_shared_reward_bias(self):
        # Each action pays half in expectation. Enumerate the two proposals crossed with both coin faces.
        def predict(s):
            return ((1,) if s != 1 else (0.5, 0.5)), 0.5

        def step(s, a, rng):
            if s == 0:
                return 0, 1, 1
            return (0.5 if a else int(rng.random() > 0.5)), 0, 2

        model = Model(predict, step)
        choices = (0.1, 0.1, 0.9, 0.9)
        coins = (0.1, 0.9, 0.1, 0.9)
        weighted = 0.25 + 0.5 / (1 + math.exp(-5))
        x = rl_smc(
            model, 1, particles=4, depth=1, rng=Tape(*choices), model_rng=Tape(*coins)
        )
        self.close(x.policy, (0.5, 0.5))
        self.assertAlmostEqual(x.value, weighted)

        # Give all descendants to slot zero. Other families retain the initial half.
        y = smcts(
            model,
            0,
            particles=4,
            depth=2,
            period=1,
            trace=True,
            rng=Tape(*([0.1] * 8), *choices, *choices),
            model_rng=Tape(*coins),
        )
        self.assertAlmostEqual(y.trace[-1].estimates[0], (0.5 + weighted) / 2)
        self.assertAlmostEqual(y.value, 0.5 + (weighted - 0.5) / 8)

    def test_mean_of_ratios(self):
        model = Model(
            lambda _: ((0.5, 0.5), 0),
            lambda _s, a, rng: (int(a and rng.random() < 0.5), 0, None),
        )
        z = rl_smc(
            model,
            None,
            particles=2,
            depth=1,
            search_beta=2,
            rng=Tape(0.1, 0.1),
            model_rng=Tape(0.9, 0.1),
            trace=True,
        )
        ratios = [math.exp(w) for w in z.trace[0].log_weights]
        self.close(ratios, (1, 2 / (1 + math.exp(2))))
        self.assertGreater(sum(ratios) / 2, 2 / (1 + math.e))

    def test_last_selection(self):
        model = Model(lambda _: ((1 / 6,) * 6, 0), lambda s, a, _: (a / 6, 0.9, s + 1))

        def search(mode):
            return tsmcts(
                model,
                0,
                particles=8,
                depth=8,
                candidates=4,
                correction=mode,
                rng=random.Random(11),
            )

        a, b = search("normalized"), search("unnormalized")
        self.assertEqual((a.rounds, a.q, a.policy), (b.rounds, b.q, b.policy))
        self.assertEqual(
            (a.cost.extra_steps, a.cost.parent_draws, a.cost.max_path), (320, 16, 5)
        )
        self.assertEqual((b.cost.extra_steps, b.cost.parent_draws), (0, 16))
        for period, expected in [(2, (1 / 3, 2 / 3)), (1, (1, 0))]:
            r = rl_smc(
                hand_model(),
                0,
                particles=2,
                depth=1,
                period=period,
                rng=Tape(0.1, 0.9, 0.1, 0.1),
                **BINARY,
            )
            self.close(r.policy, expected)

    def test_temperature_of_inner_readout(self):
        model = Model(
            lambda _: ((0.5, 0.5), 0),
            lambda s, a, _rng: (0, 1, 1) if not s else (0.05 * a, 0, 2),
        )
        x = tsmcts(
            model,
            0,
            particles=4,
            depth=1,
            candidates=2,
            rng=Tape(0.1, 0.9, 0.1, 0.9),
            gumbels=(0, 0),
        )
        self.close(x.q, [0.05 / (1 + math.exp(-5))] * 2)

    def test_bad_inputs(self):
        for m, n, depth in [(1, 2, 1), (3, 3, 2), (4, 6, 2), (4, 4, 3), (4, 4, 2)]:
            with self.assertRaises(ValueError):
                tsmcts(
                    hand_model(), 0, particles=n, depth=depth, candidates=m, rng=Tape()
                )
        for invalid in ((), (0,), (math.nan,), (-1, 2), (0.1, 0.1)):
            with self.assertRaises(ValueError):
                smcts(
                    Model(lambda _, p=invalid: (p, 0), None),
                    0,
                    rng=Tape(),
                    particles=2,
                    depth=2,
                )
        for options in ({"period": 0}, {"search_beta": -0.1}, {"correction": "other"}):
            with self.assertRaises(ValueError):
                smcts(hand_model(), 0, rng=Tape(), particles=1, depth=1, **options)


if __name__ == "__main__":
    unittest.main()
