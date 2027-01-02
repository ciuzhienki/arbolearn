"""Exercise the archive reader using only artificial rows and the frozen design."""

import math
import unittest

import design as d
import ledger
import review


def exact(h, p):
    row = dict.fromkeys(ledger.INPUTS, "0")
    row.update({k: str(n) for k, n in ledger.work(h, p).items()})
    row.update(strict="1", policy="1", probability_ok="1")
    return row


class Accounting(unittest.TestCase):
    def test_protocol(self):
        selection = d.selected(d.HERE / "selected.tsv")
        self.assertEqual(tuple(selection), review.TESTS)
        self.assertEqual(len(list(review.costs(selection))), 24)
        self.assertEqual(len(d.seeds("blind")), 256)
        self.assertTrue(set(d.reserved("blind")).isdisjoint(d.reserved("validation")))
        self.assertEqual(sum(len(list(d.grid(h))) for h in d.HORIZONS), 1764)
        self.assertEqual(sum(map(len, d.schedules(selection).values())), 22)

    def test_depth_and_work(self):
        h = 2048
        p = d.Plan("Newton", "Prior", 8, 4)
        self.assertEqual((p.depth(h), p.passes), (147, 6))
        self.assertTrue(p.eligible(h))
        w = ledger.work(h, p)
        self.assertEqual(w["applications"], 5 * 255)
        self.assertEqual(w["pairs"], 10240)
        self.assertEqual(w["derivatives"], 16384)
        j = d.Plan("Jacobi", "Prior", 64, 6)
        self.assertEqual((j.depth(h), j.passes), (537, 8))
        simple = ledger.work(h, j)
        self.assertEqual(simple["applications"], 31)
        self.assertEqual(simple["slope_rows"], 0)
        self.assertEqual(simple["shifts"], 186)
        self.assertEqual(simple["offset_compositions"], 30)
        self.assertFalse(j._replace(rounds=12).eligible(h))

    def test_wrong_count_and_false_proof(self):
        h, p = 512, d.Plan("Jacobi", "Zero", 8, 2)
        key = (0, 1, h, 4)
        r = exact(h, p)
        ref = {"hard": 1, "serial": 1}
        v = ledger.audit(key, p, r, ref)
        self.assertTrue(v["strict"])
        for change in (
            {"shifts": "0"},
            {"value_error": "0.01"},
            {"gain": "NaN"},
            {"strict": "0"},
            {"root": "0.1"},
            {"changed": "1"},
            {"value_bound": "0.0001"},
            {"probability_error": "0.0001"},
        ):
            with self.assertRaises(ValueError):
                ledger.audit(key, p, r | change, ref)

    def test_strict_and_policy_differ(self):
        p = d.Plan("Posterior", "Terminal", 4, 1)
        key = (0, 1, 128, 4)
        r = exact(128, p)
        r.update(strict="0", uncertain="1")
        v = ledger.audit(key, p, r, {"hard": 0, "serial": 0})
        self.assertEqual((v["strict"], v["policy"]), (0, 1))
        # Two settings fail on label 0. Only one of them misses the observed limit.
        a = v | {"changed": 1}
        bad, actual, reasons = review.classify(
            128, "strict", {(0, 0, 4): v, (0, 0, 64): a, (1, 0, 4): v}
        )
        self.assertEqual((bad, actual), ({0, 1}, {0}))
        self.assertEqual(reasons["proof_sign"], 3)
        self.assertEqual(reasons["greedy"], 1)
        self.assertFalse(any(ledger.failures(v, 128, "policy").values()))

    def test_missing_setting_and_paired_sum(self):
        values = {
            (i, j // 2, [4, 64][j % 2]): {"root": v}
            for i in range(256)
            for j, v in enumerate([1e6, 1e-12, -1e6, i, 0.0, 0.0])
        }
        series = review.contrasts(values)
        self.assertEqual(series[0], 1e-12 / 6)
        self.assertEqual(series[-1], math.fsum([255, 1e-12]) / 6)
        del values[254, 1, 64]
        with self.assertRaises(ValueError):
            review.contrasts(values)


if __name__ == "__main__":
    unittest.main()
