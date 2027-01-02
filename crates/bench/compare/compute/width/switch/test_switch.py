"""Small offline checks for posterior arithmetic, evidence boundaries, and joint tests."""

import hashlib
import unittest
from pathlib import Path

import policy
import study
from switch import review

P = policy.Proposal


class Switching(unittest.TestCase):
    def test_integer_table(self):
        t = policy.rates()
        self.assertEqual(len(t), 4018)
        self.assertEqual(t[48, 45, 48], 32)
        self.assertEqual(t[48, 48, 48], 296)
        self.assertEqual(t[32, 32, 48], 237)
        for (n, k, s), value in t.items():
            self.assertTrue(1 <= value <= policy.UNIT)
            if k:
                self.assertLessEqual(t[n, k - 1, s], value)
            if s:
                self.assertGreaterEqual(t[n, k, s - 1], value)

    def test_hidden_samples(self):
        counts = (32,) * 32
        fallback = 7
        for payment in (0, 16):
            paid = (16,) * 7 + (payment,)
            _, item, omitted = study.proposal(counts, paid[:4], fallback)
            self.assertEqual((item, omitted), (P(8, 237, True), 1))
            _, full, omitted = study.proposal(counts, paid, fallback)
            self.assertEqual((full.gain, omitted), (17 * (16 - payment), 0))
        self.assertEqual(study.proposal(counts, paid, 31)[1], P(8, 237, True))
        self.assertEqual(study.proposal(counts, paid, 0)[1], P(0, 0, False))
        with self.assertRaisesRegex(ValueError, "evidence layout"):
            policy.evidence(counts, paid + (10,), 7, 0)

    def test_optimizer_and_simple_controls(self):
        items = [
            P(g, r, True)
            for g, r in [
                (17, 450),
                (34, 499),
                (11, 310),
                (34, 499),
                (0, 1),
                (-1, 0),
                (1, 99),
                (7, 200),
            ]
        ]
        expected = max(
            (
                sum(x.gain for i, x in enumerate(items) if m >> i & 1),
                policy.survival(items, m),
                -m,
            )
            for m in range(256)
            if policy.survival(items, m) >= policy.LIMIT
        )
        chosen = policy.policies(items, 400, 4, 0)
        self.assertEqual(chosen["shared"], -expected[2])
        self.assertEqual(chosen["random"].bit_count(), chosen["shared"].bit_count())
        self.assertEqual(chosen["price"], 11)
        self.assertEqual(chosen["cap"], 196)
        self.assertEqual(chosen["greedy"], (1 << 6) | (1 << 7))
        self.assertGreaterEqual((10_000 - policy.EQUAL) ** 8, policy.LIMIT)
        self.assertLess((9999 - policy.EQUAL) ** 8, policy.LIMIT)
        for last, expected in ((281, 255), (282, 127)):
            mixed = [P(1, r, True) for r in (1, 3, 17, 31, 43, 59, 73, last)]
            self.assertEqual(policy.optimize(mixed), expected)
            self.assertEqual(policy.policies(mixed, 400, 2, 0)["greedy"], expected)
            self.assertEqual(
                policy.survival(mixed, 255) >= policy.LIMIT, expected == 255
            )

    def test_drift_order(self):
        truth = ((0.0,) * 32,) * 8
        new = study.drift(truth, 0)
        self.assertEqual(sum(x > 0 for row in new for x in row), 9)
        self.assertAlmostEqual(new[5][23], 8.118164830170802)
        self.assertEqual(truth[5][23], 0.0)

    def test_pool_bound_and_retention(self):
        upper = review.prior.prior.upper
        self.assertLess(upper(171, 4096, 0.05 / 6), 0.05)
        self.assertGreater(upper(172, 4096, 0.05 / 6), 0.05)
        gains = {
            ("shared", "zero"): [0.01, 0.02] * 1024,
            ("search", "zero"): [0.03, 0.05] * 1024,
            ("shared", "price"): [0.001] * 2048,
        }
        checks = [
            x
            for s in study.SCENARIOS
            for p in (*study.COUNTS, "both")
            for x in review.tests(s, p, gains, {("shared", "zero"): 0}, "price")
        ]
        self.assertEqual([x[9] for x in checks[:4]], [1, 1, 0, 0])
        self.assertEqual([x[8] for x in checks[:4]], [1, 1, 0, 0])
        self.assertAlmostEqual(checks[2][-1], 0.375)

    def test_cost_replay(self):
        stable = review.prior.before.stable
        a = "rows\tfit_us\tchoice_us\ttable_us\n136\t1\t0.2\t1\n"
        self.assertEqual(stable(a), stable(a.replace("0.2", "0.3")))
        self.assertNotEqual(stable(a), stable(a.replace("136", "72")))
        with self.assertRaisesRegex(ValueError, "missing panel"):
            next(study.read(Path(__file__) / "missing", [], {}, hashlib.sha256()))


if __name__ == "__main__":
    unittest.main()
