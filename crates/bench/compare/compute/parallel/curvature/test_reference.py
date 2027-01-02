"""Numerical consequences of the curvature and policy bounds."""

import unittest
from dataclasses import replace
from decimal import Decimal as D
from decimal import localcontext
from itertools import product

from reference import Row, compare, dot, exact, minimum_span, posterior, tilt

ZERO, ONE, HALF = D(0), D(1), D("0.5")
TOL = D("1e-60")
SPLIT = ((ONE, ZERO), (ZERO, ONE))
TIE = Row((HALF, HALF), ONE, (ZERO, ZERO), SPLIT)


def state(reward, size=1):
    return Row((ONE,), ONE, (reward,), ((ONE,) + (ZERO,) * (size - 1),))


def shift(xs, ys):
    return tuple(x + y for x, y in zip(xs, ys, strict=True))


def subtract(one, two):
    return tuple(
        tuple(x - y for x, y in zip(a, b, strict=True))
        for a, b in zip(one, two, strict=True)
    )


def error(one, two):
    return max(abs(x) for level in subtract(one, two) for x in level)


class Case(unittest.TestCase):
    def setUp(self):
        self.enterContext(localcontext()).prec = 74

    def close(self, x, y, tolerance=TOL):
        self.assertLessEqual(abs(x - y), tolerance)

    def bounded(self, target, result):
        for truth, lo, hi in zip(target, result.lower, result.upper, strict=True):
            for x, y, z in zip(truth, lo, hi, strict=True):
                self.assertLessEqual(y, x + TOL)
                self.assertLessEqual(x, z + TOL)


class Local(Case):
    def test_curvature_equality_and_limit(self):
        def ratio(prior, q, direction):
            answer = posterior(prior, ONE, q)
            mu = answer.slope
            center = dot(mu, direction)
            var = dot(mu, ((x - center) ** 2 for x in direction))
            self.close(answer.value, dot(q, answer.policy))
            return answer.curvature(direction) / var

        for a in (HALF, ONE / 5, ONE / 64):
            b = ONE - a
            self.close(ratio((a, b), (-a, -b), (ONE, -ONE)), ONE / (a * b).sqrt())
        tiny = ONE / 10
        observed = ratio(
            (tiny, tiny, 8 * tiny), (ZERO, ZERO, -D("1e32")), (ONE, -ONE, ZERO)
        )
        self.assertLess(observed, 10)
        self.close(observed, D(10), D("1e-28"))

    def test_unequal_three_action_derivative_and_envelope(self):
        prior = (ONE / 8, ONE / 4, D(5) / 8)
        c = ONE / (prior[0] * prior[1]).sqrt()
        step = D("1e-20")
        for q in ((D(3), ONE, -ONE), (ONE, ZERO, ZERO)):
            answer = posterior(prior, ONE, q)
            self.assertNotEqual(answer.policy, answer.slope)
            for h in product((-ONE, ZERO, ONE), repeat=3):
                lower = dot(answer.slope, h)
                upper = tilt(answer.slope, h, c)[0]
                change = posterior(prior, ONE, shift(q, h)).value - answer.value
                self.assertLessEqual(lower, change + TOL)
                self.assertLessEqual(change, upper + TOL)
                plus, minus = (
                    posterior(prior, ONE, shift(q, (s * x for x in h))).value
                    for s in (step, -step)
                )
                self.close((plus - minus) / (2 * step), lower, D("1e-37"))
                self.close(
                    (plus + minus - 2 * answer.value) / step**2,
                    answer.curvature(h),
                    D("1e-31"),
                )

    def test_shift_and_support(self):
        prior = (D("1e-40"), ONE - D("1e-40"))
        answer = posterior(prior, ONE, (D(5), ONE))
        self.assertEqual(answer.policy, posterior(prior, ONE, (D(15), D(11))).policy)
        self.close(answer.value, dot(answer.policy, (D(5), ONE)))
        for p in ((ZERO, ONE), (D("0.01"), ONE), (-ONE, D(2))):
            with self.assertRaises(ValueError):
                posterior(p, ONE, (ONE, ONE))
        with self.assertRaises(ValueError):
            replace(TIE, penalty=ZERO)
        with self.assertRaises(ValueError):
            replace(TIE, transition=((HALF, ONE), (ZERO, ONE)))

    def test_event_extrema_and_sharp_linear_limit(self):
        p = (ONE / 32, ONE / 4, D(23) / 32)
        q = (ONE, ONE / 8, -D(2))
        # Event {0,2} over a box, including interior scores.
        values = {}
        for h in product((-ONE, ZERO, ONE), repeat=3):
            pi = posterior(p, ONE, shift(q, h)).policy
            values[h] = pi[0] + pi[2]
        self.assertEqual(values[ONE, -ONE, ONE], max(values.values()))
        self.assertEqual(values[-ONE, ONE, -ONE], min(values.values()))
        # The two smallest a,b have ratio 1:8. Put mass close to 1:2 on them.
        step = D("1e-18")
        scores = (-3 * p[0], -3 * p[1] / 2, -D("1e25"))

        def prob(scores):
            return posterior(p, ONE, scores).policy[0]

        measured = (prob(shift(scores, (step, ZERO, ZERO))) - prob(scores)) / step
        self.close(measured, D(32) / 27, D("1e-16"))

    def test_finite_modulus_via_inverse_scores(self):
        penalty = D("0.31")
        a, b = ONE / 9, D(8) / 9

        def gap(t):
            return penalty * (b / (ONE - t) - a / t)

        for delta in (ONE / 1000, ONE / 4, D("0.999")):
            span, x = minimum_span(HALF, HALF, penalty, delta)
            self.close(x, (ONE - delta) / 2)
            self.close(span, 4 * penalty * delta / (1 - delta**2))
            span, x = minimum_span(a, b, penalty, delta)
            reverse, z = minimum_span(b, a, penalty, delta)
            self.close(reverse, span)
            self.close(z, ONE - delta - x)

            self.close(gap(x + delta) - gap(x), span)
            y = posterior((a, b), penalty, (gap(x) + span, ZERO)).policy[0]
            self.close(y - x, delta)
            for neighbor in (x + x / 1000, x - x / 1000):
                self.assertGreater(gap(neighbor + delta) - gap(neighbor), span)
        self.assertGreater(minimum_span(D("1e-160"), HALF, ONE, HALF)[0], ZERO)


class Recursion(Case):
    def test_noise_and_constant_paths(self):
        children = (state(-ONE), state(ONE))
        root = replace(state(ZERO), transition=((HALF, HALF),))
        graph = ((root,), children)
        zero = ((ZERO,), (ZERO, ZERO), (ZERO,))
        self.assertEqual(compare(graph, zero).upper, exact(graph, (ZERO,)))
        result = compare(graph, zero, coefficient=ONE)
        self.close(result.tangent[0][0], ZERO)
        self.close(result.upper[0][0], ((ONE.exp() + (-ONE).exp()) / 2).ln())
        forced = ((replace(TIE, transition=((ZERO, ONE),) * 2),), children)
        solved = compare(forced, zero)
        self.close(solved.lower[0][0], ONE)
        self.close(solved.upper[0][0], ONE)
        with self.assertRaises(ValueError):
            compare(forced, zero, coefficient=ONE)

    def test_local_scaling_can_fail(self):
        graph = (
            (replace(TIE, penalty=HALF, transition=((ONE,),) * 2),),
            (replace(TIE, rewards=(ONE, ONE), transition=((ONE,),) * 2),),
        )
        zero = ((ZERO,),) * 3
        solved = exact(graph, (ZERO,))
        self.bounded(solved, compare(graph, zero))
        parent, child = (layer[0].coefficient() for layer in graph)
        self.close(child.exp().ln() / parent, HALF)
        self.assertEqual(solved[0][0], ONE)

    def test_centering_can_help_or_hurt(self):
        t = ONE / 100
        tiny = ONE / D(10) ** 8
        child = replace(
            TIE, prior=(tiny, ONE - tiny), rewards=(t, t), transition=((ONE,),) * 2
        )
        graph = ((TIE,), (child, state(-t)))
        zero = ((ZERO,), (ZERO, ZERO), (ZERO,))
        centered = compare(graph, zero, ((ZERO,), (t, -t), (ZERO,)))
        self.bounded(exact(graph, (ZERO,)), centered)
        self.assertLess(centered.upper[0][0], t * t)
        self.assertGreater(compare(graph, zero).upper[0][0], 90 * t * t)
        # Each of the two paths now has a total residual of zero.
        graph = (
            (TIE,),
            (
                replace(child, transition=((ONE, ZERO),) * 2),
                replace(state(-t), transition=((ZERO, ONE),)),
            ),
            (state(-t), state(t)),
        )
        zero = ((ZERO,), (ZERO, ZERO), (ZERO, ZERO), (ZERO,))
        centered = compare(graph, zero, ((ZERO,), (t, -t), (-t, t), (ZERO,)))
        self.close(compare(graph, zero).upper[0][0], ZERO)
        self.assertGreater(centered.upper[0][0], ZERO)
        self.bounded(exact(graph, (ZERO,)), centered)

    def test_lower_value_alone_fails_then_one_solve_repairs_it(self):
        graph = ((TIE, TIE),) * 9
        initial = ((ZERO, -D(3) / 4),) * 9 + ((ZERO, ZERO),)
        target = exact(graph, (ZERO, ZERO))
        step = compare(graph, initial)
        self.close(error(target, step.lower), D(4) / 5)
        self.assertGreater(error(target, step.lower), error(target, initial))
        self.close(error(target, compare(graph, step.lower).lower), ZERO)

    def test_lower_rate_and_upper_iteration(self):
        skew = replace(
            TIE,
            prior=(ONE / 4, D(3) / 4),
            rewards=(ONE / 7, ONE / 3),
            transition=((D(3) / 4, ONE / 4), (ONE / 8, D(7) / 8)),
        )
        graph = ((skew, TIE),) * 8
        current = ((ZERO, ZERO),) * 9
        target = exact(graph, current[-1])
        upper = compare(graph, current).upper
        c = skew.coefficient()
        for _ in graph:
            m = error(target, current)
            step = compare(graph, current)
            self.bounded(target, step)
            self.assertLessEqual(
                error(target, step.tangent), m - (1 - (-c * m).exp()) / c + TOL
            )
            self.bounded(target, compare(graph, current, subtract(upper, current)))
            next_upper = compare(graph, upper).upper
            self.assertLessEqual(
                max(x for row in subtract(next_upper, upper) for x in row), TOL
            )
            current, upper = step.lower, next_upper
        self.close(error(current, target), ZERO)
        self.close(error(upper, target), ZERO)

    def test_changing_players_dense_transitions_and_centers(self):
        mixed = Row(
            (ONE / 8, ONE / 8, D(3) / 4),
            D(".7"),
            (ONE, HALF, -ONE),
            (*SPLIT, (HALF, HALF)),
            -1,
        )
        graph = ((mixed, TIE), (TIE, mixed), (mixed, mixed), (mixed, TIE))
        guess = ((ONE, ZERO), (-ONE, HALF), (D(8), -D(3)), (ZERO, ONE), (-HALF, ONE))
        target = exact(graph, guess[-1])
        for scale in (ZERO, -ONE, ONE):
            center = tuple(tuple(scale * x for x in line) for line in guess[:-1]) + (
                (ZERO, ZERO),
            )
            self.bounded(target, compare(graph, guess, center))
        with self.assertRaises(ValueError):
            compare(graph, guess, guess)


if __name__ == "__main__":
    unittest.main()
