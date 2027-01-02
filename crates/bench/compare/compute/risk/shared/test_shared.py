"""Check the Bridge bounds with full state transitions and separate integrals."""

import unittest
from fractions import Fraction as Q
from math import comb

from envelope import POLICIES, costs, falls, solve, to_powers
from screen import (
    BROAD,
    DELAYED,
    MIDDLE,
    PRIORS,
    RARE,
    decisions,
    evidence,
    gain,
    information,
    point,
    priced,
    severe_bound,
    severe_cut,
    static,
    tail_mass,
)


def forward(policy, p):
    """Propagate integer path masses and separate paths still free of falls."""
    rate = 3 * p.numerator
    unit = 3 * p.denominator
    lives = {(0, False): 1}
    cost = risk = 0
    for _ in range(64):
        cost *= unit
        risk *= unit
        new = {}
        for (s, fallen), count in lives.items():
            if s < 15:
                edges = ((s + 1, False, unit),)
            elif policy[s - 15] == "S":
                edges = ((s + 1, False, unit // 3), (s, False, 2 * unit // 3))
            else:
                edges = ((s + 1, False, unit - rate), (0, True, rate))
            for target, fall, weight in edges:
                transferred = count * weight
                cost += (100 if fall else 1) * transferred
                if not fallen and fall:
                    risk += transferred
                if target != 18:
                    key = target, fallen or fall
                    new[key] = new.get(key, 0) + transferred
        lives = new
    return Q(cost, unit**64), Q(risk, unit**64)


def optimal(p):
    """Reconsider all three primitives at all 18 states, including before the hazard."""
    old = [0] * 19
    scale = 1
    unit = 3 * p.denominator
    for _ in range(64):
        live = []
        for s in range(18):
            wait = unit * old[s]
            slow = unit // 3 * (2 * old[s] + old[s + 1])
            fail = 3 * p.numerator if s >= 15 else 0
            fast = fail * (old[0] + 99 * scale) + (unit - fail) * old[s + 1]
            live.append(min(slow, wait, fast) + scale * unit)
        scale *= unit
        old = [*live, 0]
    return Q(old[0], scale)


def direct(n):
    """Integrate every binomial moment from endpoint sums without finite differences."""

    def term(p, i, degree):
        return comb(degree, i) * p**i * (1 - p) ** (degree - i)

    low, high = BROAD
    result = [[] for _ in range(n + 1)]
    for j in range(10):
        degree = n + j + 1
        cdf = Q(0)
        for i in range(degree):
            cdf += term(low, i, degree) - term(high, i, degree)
            if i >= j:
                k = i - j
                result[k].append(
                    cdf * comb(n, k) / (degree * comb(degree - 1, i) * (high - low))
                )
    return tuple(map(tuple, result))


class Shared(unittest.TestCase):
    def test_forward_at_ten_distinct_rational_points(self):
        for p in (
            0,
            Q(1, 500),
            Q(1, 100),
            Q(1, 50),
            Q(1, 10),
            Q(3, 25),
            Q(1, 3),
            Q(9, 20),
            Q(1, 2),
            1,
        ):
            for name in POLICIES:
                self.assertEqual(
                    forward(name, Q(p)), (point(costs(name), p), point(falls(name), p))
                )

    def test_bellman_at_rational_points(self):
        for p in (Q(1, 50), Q(3, 25), Q(9, 20), Q(1)):
            self.assertEqual(optimal(p), costs("SSS")[0])
        self.assertLess(optimal(Q(1, 500)), costs("SSS")[0])
        for x in (Q(0), Q(1, 3), Q(1, 2), Q(4, 5), Q(1)):
            p = (1 + 9 * x) / 500
            oracle = optimal(p)
            for mode in ("lower", "feasible"):
                row, scale = solve(1, 10, 500, mode)
                value = point(to_powers(row), x) / scale
                if mode == "lower":
                    self.assertLessEqual(value, oracle)
                else:
                    self.assertGreaterEqual(value, oracle)

    def test_value_of_perfect_information(self):
        for prior in ((MIDDLE,), (DELAYED,)):
            self.assertEqual(information(prior, True), (0, 0))
            self.assertEqual(static(prior)[0], "SSS")
        for name, minimum in (
            ("Rare", 115835),
            ("Continuous", 87713),
            ("Outer", 1091550),
        ):
            lo, hi = information(PRIORS[name], False)
            self.assertLessEqual(hi - lo, Q(1, 10**7))
            self.assertEqual(int(10**6 * lo), minimum)
            self.assertGreater(information(PRIORS[name], True)[0], hi)

    def test_trial_threshold(self):
        law = (BROAD,)
        for n in (65, 66):
            self.assertEqual(evidence(law, n), direct(n))
        self.assertEqual(decisions(law, 65), ("SSS",) * 66)
        self.assertEqual(decisions(law, 66), ("FSS",) + ("SSS",) * 66)
        self.assertEqual(gain(law, 65), (0, 0))
        self.assertGreater(gain(law, 66)[0], 0)
        self.assertLess(gain(law, 96)[0], Q(1, 20))
        self.assertGreater(gain(law, 192)[0], Q(1, 20))
        self.assertEqual(decisions(law, 96), ("FFF",) + ("SSS",) * 96)

    def test_risk_and_counterexamples(self):
        self.assertEqual(static((RARE,))[0], "FFF")
        self.assertGreater(gain(PRIORS["Outer"], 96)[1], Q(1, 200))
        lo, hi = severe_cut()
        self.assertLessEqual(point(costs("FFF"), lo), 200)
        self.assertGreater(point(costs("FFF"), hi), 200)
        self.assertGreater(tail_mass((DELAYED,), hi), Q(1, 3))
        self.assertLess(severe_bound(decisions((BROAD,), 96), (BROAD,)), Q(1, 10**9))
        for fee, increasing in ((0, True), (Q(1, 10), False)):
            skill, primitive = priced(Q(1, 50), fee)
            self.assertEqual(skill > primitive, increasing)


if __name__ == "__main__":
    unittest.main()
