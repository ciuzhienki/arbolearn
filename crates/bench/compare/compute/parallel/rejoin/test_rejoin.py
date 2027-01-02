"""Small offline checks of the schedule, stream, and decision criteria."""
# usage: test_rejoin.py

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from audit import read
from oracle import SIDE, TOTAL, Stream, reconstruct, start, transition
from record import check_arch, consume, encode, jobs
from summary import advance, contrast, evidence, interval, risk, work, work_limit


class Checks(unittest.TestCase):
    def test_exact_quantile_can_require_an_extra_word(self):
        boundary, remainder = divmod(SIDE << 64, TOTAL)
        self.assertGreater(remainder, 0)
        for tail, expected in [(0, -1), (2**64 - 1, 0)]:
            draws = iter([boundary, tail])
            rng = Stream(0)
            rng.word = draws.__next__
            self.assertEqual(rng.offset(), expected)
            self.assertIsNone(next(draws, None))

    def test_aligned_fall_and_wall(self):
        # The center of a direction has no slip.
        a, b = Stream(7), Stream(7)
        a.word = b.word = lambda: 1 << 63
        self.assertEqual(transition(0, 36, 1, a), (36, -100, False, True))
        self.assertEqual(transition(0, 36, 2, b), (36, -1, False, False))
        self.assertEqual(transition(1, 4, 2, b), (5, 0, True, True))

    def test_complete_and_partial_match_static_native_fixtures(self):
        cliff, n = start(0, 17, 29)
        lake, m = start(1, 17, 29)
        self.assertEqual((cliff, n, lake, m), (36, 27, 0, 27))
        large = reconstruct(0, cliff, [1] * 48, 129, 11)
        self.assertEqual(large[0], [[7656, 8783], [7656, 8783], [2074, 4591]])
        self.assertEqual(large[1][:4], [3, 1, 0, 3])
        self.assertEqual(large[2][-1][3], -267)
        self.assertEqual(sum(x["adjusted"] for x in evidence([large])), 1)
        small = reconstruct(1, lake, [2] * 16, 32, 11)
        self.assertEqual(small[0], [[90, 68], [90, 68], [57, 61]])
        self.assertEqual(small[1][:4], [0, 0, 0, 1])
        self.assertEqual(small[2][0][8:12], [128, 0, 0, 0])
        self.assertEqual(sum(x["adjusted"] for x in evidence([small])), 0)

    def test_endpoint_bound_counts_the_distinct_first_steps(self):
        row = [0] * 16
        row[6] = 7
        other = row.copy()
        other[0] = 1
        self.assertEqual(work_limit([row, other]), (8, 7))
        other[15] = 1
        self.assertEqual(work_limit([row, other]), (14, 7))
        other[15] = 0
        other[6] = 3
        self.assertEqual(work_limit([row, other]), (10, 7))

    def test_independent_control(self):
        trial = reconstruct(1, 0, [0] * 16, 0, 11)
        self.assertEqual(trial[0], [[448, 0]] * 3)
        self.assertEqual(trial[1], [])
        self.assertEqual(sum(r["steps"] for r in risk([trial], 1)), 448)
        trial.append([[12, 12, 14]] * 5)
        self.assertEqual([x["charged"] for x in work([trial])], [6 * 448] * 3)

    def test_simultaneous_bounds_and_strict_latency(self):
        a, b = interval(list(range(1, 97)))
        self.assertEqual((a, b), (34, 63))
        tail = sum(math.comb(96, i) for i in range(a))
        self.assertLessEqual(480 * tail, 1 << 96)
        self.assertGreater(480 * (tail + math.comb(96, a)), 1 << 96)
        for elapsed, expected in ((89, "yes"), (90, "no")):
            row = [[[100, 0], [100, 0], [80, 0]], [], [], [[110, 100, elapsed]] * 5]
            result = contrast([row] * 96, True)
            self.assertEqual(result["work"], "yes")
            self.assertEqual(result["latency"], expected)

    def test_gate_needs_both_budgets_on_one_task(self):
        panel = SimpleNamespace(runs={})
        for t in (0, 1):
            for j, b in enumerate((32, 129)):
                panel.runs[0, t, b] = [[[100, 0], [100, 0], [90 if j == t else 91, 0]]]
        self.assertFalse(advance(panel))
        panel.runs[0, 0, 129][0][2][0] = 90
        self.assertTrue(advance(panel))

    def test_pair_budgets_only_within_task(self):
        plans = {}
        for label, cmd in jobs("development", bytes(16)):
            if label[0] == "run":
                plans[label[1:]] = cmd[3]
        self.assertEqual(len(set(plans.values())), 64)
        self.assertEqual(plans[0, 0, 32], plans[0, 0, 129])
        self.assertNotEqual(plans[0, 1, 0], plans[0, 1, 32])

    def test_architecture_and_disclosed_fallback(self):
        check_arch("development", "x86_64", None)
        check_arch("validation", "aarch64", None)
        check_arch("validation", "x86_64", "offline host")
        with self.assertRaises(ValueError):
            check_arch("development", "aarch64", None)
        with self.assertRaises(ValueError):
            check_arch("validation", "x86_64", None)

    def test_only_one_attempt_per_permit(self):
        fields = ("development", "x86_64", "lock", None, "binary")
        permit_data = dict(
            zip(("stage", "arch", "freeze", "selection", "worker"), fields, strict=True)
        )
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "permit.json"
            path.write_bytes(encode({**permit_data, "attempt": 1, "fallback": None}))
            consume(path, *fields)
            with self.assertRaises(FileExistsError):
                consume(path, *fields)

    def test_missing_archive_is_an_error(self):
        with (
            tempfile.TemporaryDirectory() as work,
            self.assertRaisesRegex(ValueError, "missing development"),
        ):
            read(Path(work), "development", "", None, "", {})


if __name__ == "__main__":
    unittest.main()
