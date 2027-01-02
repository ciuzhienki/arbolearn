"""Prove access boundaries with fixtures. No archive or external tools are needed."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import disclose as d
import review


def track(first=800, *, sign=0, change=0, ns=5):
    """Alter only the suffix starting with the specified stage."""
    checks, hist = [], Counter()
    for k, n in enumerate(d.TARGETS[1:]):
        new = n - d.TARGETS[k]
        hist[4 + (sign if k >= change else 0)] += new
        moves = 50 * n + (first - 800 if k >= change else 0)
        elapsed = n if k < change else n + ns
        counts = tuple(hist[i] for i in range(9))
        checks.append(d.ledger.Sample(n, moves, elapsed, counts, 0))
    return d.ledger.Game(0, 1, 0, tuple(checks), ())


class TestDisclosure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores, cls.ranks, _ = d.tables(d.SOURCE)

    def play(self, pool, mode, cap):
        return d.compare(pool, mode, cap, 128, self.scores, self.ranks)[0]

    def test_equal_pay_cannot_detect_a_peek(self):
        cheap, dear = track(800, sign=1), track(900, sign=-1)
        for mode in d.priority.ALL:
            first = self.play([cheap, dear], mode, 850)
            second = self.play([dear, cheap], mode, 850)
            self.assertEqual((first.moves, second.moves), (850, 850))
            self.assertEqual((first.trace[0][0], second.trace[0][0]), (0, 0))
            self.assertEqual((first.mask, second.mask), (1, 0))
            self.assertEqual((first.partial, second.partial), (50, 850))
        # A lookahead rule can spend the same amount but choose slot 1.
        paths = [(0, dear.checks), (0, cheap.checks)]

        def cheat(opened, *_):
            return min(opened, key=lambda i: paths[i][1][0].steps)

        with patch.object(d.priority, "choose", cheat):
            stolen = d.priority.play(paths, "slot", 850, self.ranks)
        self.assertEqual((stolen.moves, stolen.trace[0][0]), (850, 1))

    def test_forbidden_reads(self):
        pool = [track(), track()]
        with d.Guard() as guard:
            paths = guard.paths(pool)
            first, second = (p[1] for p in paths)
            with self.assertRaisesRegex(ValueError, "unselected"):
                _ = first[0]
            opened = {i: d.priority.State(0) for i in range(2)}
            d.priority.choose(opened, "slot", 0, 799, self.ranks)
            with self.assertRaisesRegex(ValueError, "unselected"):
                _ = second[0]
            with self.assertRaisesRegex(ValueError, "unpaid"):
                _ = first[1]
            partial = first[0]
            self.assertEqual(partial.steps, 800)
            self.assertFalse(hasattr(partial, "counts"))

    def test_later_interruption_hides_current_and_previous_histograms(self):
        for stop in range(1, 5):
            with d.Guard() as guard:
                path = guard.paths([track()])[0][1]
                for k in range(stop + 1):
                    cost = 50 * (d.TARGETS[k + 1] - d.TARGETS[k])
                    budget = cost - int(k == stop)
                    d.priority.choose(
                        {0: d.priority.State(0, k)}, "slot", 0, budget, {}
                    )
                    observation = path[k]
                    if k < stop:
                        self.assertTrue(hasattr(observation, "counts"))
                self.assertIsInstance(observation, d.Cost)
                self.assertIsInstance(path[stop - 1], d.Cost)
                self.assertFalse(hasattr(path[stop - 1], "net"))
                with self.assertRaisesRegex(ValueError, "unpaid"):
                    _ = path[stop]

    def test_positive_mean_is_not_the_gate(self):
        hist = (0, 0, 33, 0, 0, 0, 31, 0, 0)
        x = d.ledger.Sample(64, 3200, 64, hist, 0)
        self.assertEqual(x.net, 4)
        self.assertFalse(d.classify(x)[0])
        self.assertFalse(d.priority.sufficient(x))

    def test_audit_stop_and_severity(self):
        h = (0, 0, 0, 1024, 0, 0, 0, 0, 0)
        a = d.ledger.Sample(1024, 1, 1, h, 1)
        b = a._replace(severity=0)

        def inspect(x):
            return review.confirm_audits(
                [track()._replace(audits=(d.ledger.Audit(x, x),))]
            )

        self.assertEqual(inspect(a), 1)
        with self.assertRaisesRegex(ValueError, "classification"):
            inspect(b)
        with self.assertRaisesRegex(ValueError, "first audit"):
            inspect(b._replace(counts=(0, 0, 0, 0, 1024, 0, 0, 0, 0)))

    def test_guard_rejects_an_illicit_order(self):
        with d.Guard() as guard:
            paths = guard.paths([track(900), track(800)])
            guard.original = lambda *_: min(
                range(2), key=lambda i: paths[i][1][0].steps
            )
            with self.assertRaisesRegex(ValueError, "unselected"):
                d.priority.play(paths, "slot", 850, self.ranks)

    def test_intervene_at_every_stage(self):
        for method in d.priority.ALL:
            reference = self.play([track(), track()], method, 30000)
            for k in range(5):
                j = next(i for i, t in enumerate(reference.trace) if t[:2] == (0, k))
                for sign in (-1, 1):
                    g = track(900, sign=sign, change=k, ns=77777)
                    trial = self.play([g, track()], method, 30000)
                    self.assertEqual(trial.trace[:j], reference.trace[:j])
                    self.assertEqual(trial.trace[j][:-1], reference.trace[j][:-1])

    def test_observed_information_can_matter(self):
        first = d.dispatch({0: 0, 1: 1}, "evidence", 8192, 0, self.scores)
        second = d.dispatch({0: 0, 1: 1}, "evidence", 8192, 0, self.scores)
        self.assertEqual(next(first), next(second))
        self.assertNotEqual(
            first.send((800, False, 0))[0], second.send((800, False, 4))[0]
        )
        stage = d.dispatch({0: 0}, "stage", 8192, 0, self.scores)
        next(stage)
        with self.assertRaisesRegex(ValueError, "private bin"):
            stage.send((800, False, 4))

    def test_interrupted_result_and_audit_are_invisible(self):
        surprise = d.ledger.Audit(object(), object())
        for method in d.priority.ALL:
            a = track(sign=1)._replace(audits=(surprise,))
            b = track(sign=-1)._replace(audits=())
            self.assertEqual(self.play([a], method, 799), self.play([b], method, 799))
            self.assertEqual(self.play([a], method, 800).mask, 1)
            self.assertEqual(self.play([b], method, 800).mask, 0)

    def test_diagnostic_does_not_spend_unfinished_pairs(self):
        g = track(sign=1)
        self.assertEqual(review.fixed([g], 3199, 64), (3199, 32, 0, 0))
        self.assertEqual(review.fixed([g], 3200, 64), (3200, 64, 1, 1))
        self.assertEqual(review.fixed([g], 8192, 256), (8192, 128, 0, 0))
        self.assertEqual(d.restricted([g], "slot", 799, 0, self.scores)[1], 0)

    def test_last_preserves_a_paid_positive_result_when_interrupted(self):
        game = track()
        checks = tuple(
            x._replace(counts=(0, 0, 0, 0, x.n - 1, 1, 0, 0, 0)) for x in game.checks
        )
        game = game._replace(checks=checks)
        action, last = d.restricted([game], "evidence", 810, 0, self.scores)
        self.assertEqual((action.partial, action.mask, last), (10, 0, 1))
        self.assertEqual(review.fixed([game], 810, 64), (810, 16, 0, 0))

    def test_missing_archive(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "inventory"),
        ):
            review.verify_archive(Path(tmp))


if __name__ == "__main__":
    unittest.main()
