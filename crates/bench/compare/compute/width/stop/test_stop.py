"""Checks for the proof, architecture comparison, and statistical gates."""

import gzip
import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import audit as a
import estimates as e
import package
import review


def sample():
    menu = a.v.initial.Menu(2, (4,) * 32, tuple(range(32)), 0)
    labels = tuple(9 * j / 32 for j in range(32))
    return (menu, (14, 15, 16, 12), labels, labels)


class Rule(unittest.TestCase):
    def test_all_integer_states(self):
        rows = list(a.exhaustive())
        self.assertEqual(sum(r[2] for r in rows), 3060)
        self.assertEqual(sum(r[3] for r in rows), 3036132)
        self.assertTrue(all(0 < r[4] < r[3] for r in rows))

    def test_prior_can_change_omission(self):
        m, h, _, _ = sample()
        self.assertEqual(a.risks(4, "U")[18][20], 318)
        self.assertEqual(a.risks(4, "M")[18][20], 609)
        self.assertEqual(a.shorten(m, h, 0, "U"), 4)
        self.assertEqual(a.shorten(m, h, 0, "M"), 2)
        # A perfect payment can at most tie the rejected challenger.
        self.assertEqual(a.shorten(m, (10, 16, 16, 0), 0, "U"), 2)

    def test_increasing_risk_breaks_the_certificate(self):
        rows = [list(row) for row in a.risks(4, "U")]
        rows[0][20] = 501
        with self.assertRaisesRegex(ValueError, "feasible improvement skipped"):
            a.prove(4, rows)

    def test_reject_leaks_and_corrupt_clocks(self):
        pool = a.expected("debug", 0, "U", [sample()] * 8)
        row = ["D", "0", "1", *pool.records[1]]
        clocks = [50, 2, 7, 1, 1, 1, 1, 1, 1, 1]
        review.decision(row, {"test": clocks}, 0, 1, pool)
        for bad in (
            [*row[:-1], row[-1] + ",16"],
            [*row[:4], "256", *row[5:]],
            [*row[:1], "1", *row[2:]],
        ):
            with self.assertRaises(ValueError):
                review.decision(bad, {"test": clocks}, 0, 1, pool)
        for bad in ([*clocks[:-1], 0], [0, 0, *clocks[2:]], [-1, *clocks[1:]]):
            with self.assertRaises(ValueError):
                review.decision(row, {"test": bad}, 0, 1, pool)
        with self.assertRaises(ValueError):
            review.decision(["D", "1", *row[2:]], {"test": clocks}, 1, 1, pool)

    def test_hidden_payments_cannot_affect_omission(self):
        m, h, _, _ = sample()
        for law in a.LAWS:
            self.assertEqual(a.shorten(m, h, 0, law), a.shorten(m, h[:2], 0, law))
            self.assertEqual(
                a.shorten(m, h, 0, law), a.shorten(m, (*h[:2], 0, 0), 0, law)
            )


class Design(unittest.TestCase):
    def test_balanced_pair_order(self):
        rows = [list(a.order(i)) for i in range(16)]
        arms = {(j, k) for j in range(8) for k in range(2)}
        self.assertTrue(all(set(row) == arms for row in rows))
        for position in zip(*rows, strict=True):
            self.assertEqual(set(position), arms)
        self.assertTrue(
            all(
                x + 1 == y or x == y + 1
                for row in rows
                for (_, x), (_, y) in zip(row[::2], row[1::2], strict=True)
            )
        )

    def test_upper_and_rare_losses(self):
        for n, k in ((4224, 170), (126, 0)):
            self.assertLess(e.upper(k, n), 0.05)
            self.assertGreater(e.upper(k + 1, n), 0.05)
        self.assertGreater(e.upper(0, 125), 0.05)
        self.assertEqual(e.upper(0, 0), 1.0)
        pool = a.expected("debug", 0, "U", [sample()] * 8)
        item = e.outcome(pool, "stable")
        metrics = e.quality([item] * 4)[1]
        self.assertFalse(math.isfinite(metrics[1]))

    def test_ratio_unbounded_and_direct_test(self):
        full = [[0.1] * 131 + [5000.0]] * 2
        short = [[1.0] * 132] * 2
        self.assertEqual(e.lower(full, short, 0), -math.inf)
        full = [[100 + (i % 7) for i in range(132)]] * 2
        for scale in (0.90, 0.99):
            short = [
                [scale * x + (i % 2 - 0.5) for i, x in enumerate(xs)] for xs in full
            ]
            for lag in (0, 4, 16):
                limit = e.lower(full, short, lag)
                self.assertLess(limit, 1 - scale)
                self.assertGreater(limit, 1 - scale - 0.01)
                self.assertEqual(limit > 0.02, scale < 0.98)

    def test_warm_charges_use_same_pair_average(self):
        groups = review.Groups()
        for m in range(2):
            groups.warm["x", "p", m] = [100 + 200 * m, 20]
            groups.clocks["x", "p", 1, m] = [
                (0, 0, 700, 100, 100, 100, 100, 100, 100, 100, 32)
            ] * 10
        both = [e.work(groups, "x", "p", 1, m) for m in range(2)]
        self.assertEqual(both[0][1], both[1][1])
        self.assertEqual(both[0][2], (0.022, 0.032))

    def test_truncation_and_cross_host_disagreement(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for host in a.HOSTS:
                f = root / review.filepath(host, a.PANELS[0])
                f.write_bytes(gzip.compress(f"P\t{host}\n".encode()))
            with self.assertRaises(ValueError):
                review.hosts(root, True)
            with review.ExitStack() as files:
                _, take = review.logs(
                    root, a.PANELS[0], a.HOSTS, hashlib.sha256(), files
                )
                with self.assertRaisesRegex(ValueError, "cross-processor"):
                    take("P", 0, 0)
            with self.assertRaises(ValueError):
                review.compare({"missing.tsv": ""}, root, False)

    def test_partial_or_unrelated_packages(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                package.package(root / "missing", root / "bundle", {}, 32)
            streams = list(package.jobs("trial", "debug", 2))
            self.assertEqual(streams[0], "trial")
            self.assertEqual(len(streams), 3)
            self.assertEqual(len(set(streams[1].split("\t")[1:])), 2)


if __name__ == "__main__":
    unittest.main()
