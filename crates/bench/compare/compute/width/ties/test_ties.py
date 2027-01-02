"""Test analytical identities, quotas, and paired checks without measurements."""

import hashlib
import itertools
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import samples
from ties import review


def example():
    scores = (9.0,) * 4 + (0.0,) * 28
    truth = (4.0, 6.0, 5.0, 8.0) + (0.0,) * 28
    root = samples.Root(0, truth, scores, scores)
    hits = (4, 8, 0, 16) + (0,) * 28
    return samples.Menu(root, 2, (32,) * 4 + (0,) * 28, hits, 1, 4)


class Ties(unittest.TestCase):
    def test_value_table_and_reversal(self):
        values = samples.VALUES
        self.assertEqual(len(values), 561)
        scale = 9 / (50 * math.comb(49, 16) ** 2)
        self.assertAlmostEqual(values[32, 32] * scale, 0.06345907587639114)
        self.assertGreater(values[31, 31], values[28, 27])
        self.assertGreater(values[28, 27], values[32, 32])
        self.assertEqual(values[32, 16], 0)
        self.assertTrue(all(v >= 0 for v in values.values()))

    def test_masks_preserve_cost(self):
        leads = [(32, 32), (28, 27), (29, 28)] + [(32, 30)] * 5
        for n in (0, 1, 3, 8):
            pool = [(32, 32)] * n + leads[n:]
            if not n:
                pool[0] = (31, 31)
            plans = samples.assignments(pool, 3)
            self.assertEqual({sum(plans[k]) for k in samples.MATCHED}, {2 * n})
        initial = samples.assignments(leads, 17)
        self.assertEqual(initial["low"].index(2), 0)
        self.assertEqual(initial["value"].index(2), 1)
        self.assertEqual(initial["shift"].index(2), 7)
        leads[2] = (31, 31)
        changed = samples.assignments(leads, 17)
        self.assertEqual(changed["low"].index(2), 2)
        self.assertEqual(changed["value"].index(2), 2)

    def test_later_visits_carry_the_same_sample(self):
        for a in range(17):
            for b in range(17):
                q = 9 * a / 16
                sequence = [q]
                for _ in range(15):
                    sequence.append(0.9 * (b / 16 + sequence[-1]))
                for d in (2, 4, 8, 16):
                    c = (1 - 0.9**d) / (0.1 * d)
                    v = (statistics.fmean(sequence[:d]) - c * q) / (1 - c)
                    self.assertAlmostEqual(v * 16 / 9, b)

    def test_payment_checks_and_outside_tie_draw(self):
        def batch(name, k, cell):
            return samples.check(
                ["D", name, "100", "1", "0", *([cell] * 8)],
                name,
                (k,) * 8,
                [example()] * 8,
                hashlib.sha256(),
            )

        self.assertEqual(batch("zero", 0, "2,0,1,0,2").chosen[0], 2)
        self.assertEqual(batch("first", 0, "0,0,1,0,0").chosen[0], 0)
        self.assertEqual(batch("single", 1, "1,2,1,2,0,4").chosen[0], 1)
        self.assertEqual(batch("perfect", 2, "1,4,1,4,1,4,8").chosen[0], 1)
        self.assertEqual(batch("w4", 4, "3,8,1,8,1,4,8,0,16").coverage, 8)
        for cell in (
            "1,4,1,4,1,4",
            "1,4,1,4,1,4,7",
            "0,4,1,4,1,4,8",
            "1,4,1,3,1,4,8",
            "1,4,1,4,0,4,8",
        ):
            with self.assertRaises(ValueError):
                batch("low", 2, cell)

    def test_balanced_positions_and_predecessors(self):
        orders = [[(i + j) % 16 for j in samples.ORDER] for i in range(16)]
        self.assertTrue(all(len(set(col)) == 16 for col in zip(*orders, strict=True)))
        self.assertEqual(
            len({pair for row in orders for pair in itertools.pairwise(row)}), 240
        )

    def test_selection_and_constant_quota(self):
        def data(regrets):
            arms = {
                k: SimpleNamespace(regret=[r] * 8)
                for k, r in zip(samples.FIXED, regrets, strict=True)
            }
            return [SimpleNamespace(arms=arms)]

        name, _ = review.select(data([1, 1, 2, 2]), data([4, 3, 1, 2]))
        self.assertEqual(name, "w4")
        self.assertEqual(review.test([0.0] * 128, 0, -0.001)[5], 0)
        self.assertEqual(review.test([0.0] * 4096, 171, None)[5], 1)
        self.assertEqual(review.test([0.0] * 4096, 172, None)[5], 0)

    def test_retain_an_offer_without_payment_evidence(self):
        m = example()
        self.assertEqual(m.winner(2), 1)
        self.assertEqual(m.retain(1), 1)
        self.assertEqual(m.retain(2), 2)
        changed = m._replace(hits=(16, *m.hits[1:]))
        self.assertEqual(changed.retain(1), 0)
        lower = m._replace(hits=(14, 14, *m.hits[2:]))
        self.assertEqual(lower.retain(2), 2)
        q = (9.0, 8.4375) + (0.0,) * 30
        r = (8.4375, 9.0) + (0.0,) * 30
        root = samples.Root(0, m.root.truth, q, r)
        self.assertEqual(root.mean[:2], [0, 1])

    def test_two_step_envelope(self):
        self.assertGreater(samples.RANGE, 0.01)
        self.assertLess(review.guard([0.0] * 4096)[-1], 0.001)
        self.assertGreaterEqual(review.guard([samples.RANGE] * 4096)[-1], samples.RANGE)
        self.assertGreater(review.guard([0.0] * 2048 + [0.05] * 2048)[-1], 0.001)

    def test_only_times_are_excluded(self):
        raw = "rows\ttable_us\tshared_draws\n4\t200\t16\n"
        clean = review.before.stable
        self.assertEqual(clean(raw), clean(raw.replace("200", "0")))
        self.assertNotEqual(clean(raw), clean(raw.replace("16", "15")))

    def test_missing_archive_is_an_error(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "missing panel"),
        ):
            list(samples.read(Path(tmp) / "none", [], hashlib.sha256()))


if __name__ == "__main__":
    unittest.main()
