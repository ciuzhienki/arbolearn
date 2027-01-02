"""Hand checks for shaping, boundaries, and particle families."""

import sys
import unittest
from fractions import Fraction as F
from random import Random

from count import Kind, law, score, summary
from models import HERE, Model, centered, close, example, shifted, tsmcts

sys.path.insert(0, str(HERE.parent / "paths"))
try:
    from pmcts import pmcts
finally:
    del sys.path[0]


class Potential(unittest.TestCase):
    def test_discounted_prefixes_and_early_termination(self):
        # The final observation can be a time limit. Its bootstrap changes too.
        phi = (3, -4, 2, 9)
        discounts = (F(1, 2), F(3, 4), 0)
        gains = (1, 3, -5)
        base = shaped = 0
        product = 1
        for i, d in enumerate(discounts):
            base += product * gains[i]
            shaped += product * (gains[i] + d * phi[i + 1] - phi[i])
            product *= d
            v = 8 - i
            with_boundary = shaped + product * (v - phi[i + 1])
            self.assertEqual(with_boundary, base + product * v - phi[0])
            self.assertEqual(shaped - base + phi[0], product * phi[i + 1])
            self.assertEqual(with_boundary == shaped + product * v, not product)

    def test_a_missing_bootstrap_can_reverse_a_decision(self):
        # Two truncated paths have identical immediate rewards but different end potentials.
        leaf = (F(1), F(0))
        phi = (F(0), F(2))
        discount = F(1, 2)
        correct = [discount * (p + x - p) for p, x in zip(phi, leaf, strict=True)]
        stale = [discount * (p + x) for p, x in zip(phi, leaf, strict=True)]
        self.assertGreater(correct[0], correct[1])
        self.assertLess(stale[0], stale[1])

    def test_occupancy_and_stale_estimates(self):
        # With two A labels, a parent collision makes one stale even when A is the only action.
        draws = law(2, F(1, 4), select=True)
        self.assertEqual(draws[Kind(2, 2, 1, 0)], F(1, 8))
        self.assertEqual(score(Kind(2, 2, 1, 0)), F(3, 5))
        self.assertEqual(draws[Kind(2, 1, 0, 1)], F(8, 25))
        self.assertEqual(score(Kind(2, 1, 0, 1)), 0)
        self.assertEqual(draws[Kind(2, 1, 1, 1)], F(4, 25))
        self.assertEqual(score(Kind(2, 1, 1, 1)), F(6, 5) * 4096 / 4097)

    def test_direct_control_needs_only_one_good_draw(self):
        direct = summary(F(1), select=False, direct=True)
        self.assertEqual(direct.hit, F(63, 64))
        self.assertEqual(direct.regret, F(53, 640))
        self.assertEqual((direct.lost, direct.missed_alive), (0, 0))

    def test_raw_centered_and_normalized_do_not_have_the_same_target(self):
        # Two identical observed scores with a zero critic need different probability corrections when a sibling's score changes.
        self.assertEqual([F(2, 1 + sibling) for sibling in (1, 3)], [1, F(1, 2)])

    def test_two_level_updates_at_time_limits_and_unequal_true_ends(self):
        def phi(s):
            return 0 if s is None else (4 - sum(s)) / 16

        def predict(s):
            if s is None:
                return (1.0,), 0.0
            return (0.25, 0.75), (1 + sum(s)) / 32

        def step(s, action, rng):
            if s is None:
                return 0, 0, None
            if (s == (0,) and not action) or len(s) == 4:
                return -0.25, 0, None
            return action / 8, (2 + action) / 4, s + (action,)

        def execute(table, normal, depth):
            source, start = (table, ()) if normal else centered(table, ())
            return tsmcts(
                source,
                start,
                particles=8,
                candidates=2,
                depth=depth,
                period=2,
                rng=Random(13),
                correction="normalized" if normal else "unnormalized",
                trace=True,
            )

        base = Model(predict, step)
        for normal in (True, False):
            for depth in (3, 5):
                x = execute(base, normal, depth)
                y = execute(shifted(base, phi), normal, depth)
                self.assertEqual((x.cost, x.action), (y.cost, y.action))
                close(x.value, y.value + normal * phi(()))
                for a, b in zip(x.q, y.q, strict=True):
                    close(a, b + normal * phi(()))
                for i, (left, right) in enumerate(zip(x.trace, y.trace, strict=True)):
                    self.assertEqual(left.parents, right.parents)
                    self.assertEqual(left.actions, right.actions)
                    for a, b in zip(left.log_weights, right.log_weights, strict=True):
                        close(a, b)
                    delta = normal * phi((x.depths[i].arm,))
                    for a, b in zip(left.estimates, right.estimates, strict=True):
                        close(a, b + delta)

    def test_every_adjusted_path_and_history_in_particle_search(self):
        # Shorten one arm, vary discounts elsewhere, and preserve a noisy critic.
        original = example(2)

        def step(s, a, rng):
            r, d, child = original.step(s, a, rng)
            if child == (2,) or child[:2] == (1, 1):
                d = 0
            elif len(child) % 2:
                d /= 2
            return r, d, child

        def phi(s):
            if len(s) == 6 or s == (2,) or s[:2] == (1, 1):
                return 0
            return (2 * sum(s) - len(s) + 3) / 8

        base = Model(original.predict, step)
        translated = shifted(base, phi)
        cases = set()
        for mode in ("pmcts", "simple", "sis"):
            for n in (1, 3, 8):
                options = {"particles": n, "iterations": 7, "mode": mode, "trace": True}
                x = pmcts(base, (), rng=Random(23), **options)
                y = pmcts(translated, (), rng=Random(23), **options)
                self.assertEqual((x.cost, x.action), (y.cost, y.action))
                close(x.value, y.value + phi(()))
                for a, b in zip(x.policy + x.acting, y.policy + y.acting, strict=True):
                    close(a, b)
                for q, z in zip(x.q, y.q, strict=True):
                    if q is None:
                        self.assertIsNone(z)
                    else:
                        close(q, z + phi(()))
                for left, right in zip(x.trace, y.trace, strict=True):
                    self.assertEqual(left.paths.keys(), right.paths.keys())
                    self.assertEqual(left.updates.keys(), right.updates.keys())
                    for path, u in left.paths.items():
                        v = right.paths[path]
                        self.assertEqual(u.copies, v.copies)
                        close(u.log_weight, v.log_weight)
                        close(u.log_correction, v.log_correction)
                        close(u.reward_to_go, v.reward_to_go + phi(()))
                        if u.copies > 1:
                            cases.add("duplicate")
                        if len(path) > 1:
                            cases.add("continuation")
                        if path in left.updates:
                            cases.add("terminal")
                        if u.log_correction:
                            cases.add("retrospective")
                    for path, u in left.updates.items():
                        v = right.updates[path]
                        close(u.value, v.value + phi(path))
                        close(u.estimate, v.estimate + phi(path))
                        close(u.ess, v.ess)
                        close(u.particle_ess, v.particle_ess)
                        close(u.mass, v.mass)
        self.assertEqual(
            cases, {"duplicate", "terminal", "continuation", "retrospective"}
        )


if __name__ == "__main__":
    unittest.main()
