"""Check policy ranking, source sampling, and transfer without archived observations."""

import io
import itertools
import math
import struct
import tempfile
import unittest
from pathlib import Path

import panel
import review
import values


class TransferTests(unittest.TestCase):
    def test_first_eligible_and_reverse_checkpoint_order(self):
        self.assertEqual(panel.choose([0.0, 1.0, 1.0 + 0.5e-10]), 1)
        self.assertEqual(panel.choose([0.0, 0.8e-10, 1.6e-10]), 1)
        self.assertEqual(review.best([0.0] * 16), (8, 0))
        self.assertEqual(
            review.best([100.0, 0.0, 1.0, *([0.0] * 11), 2.0, 0.0]), (7, 1)
        )

    def test_all_batches_bind_to_source_and_budget(self):
        root = "07" * 16
        a, b = list(panel.jobs("development", root))[:2]
        self.assertEqual(len(set(a.seeds + b.seeds)), 32)
        self.assertEqual(a, next(panel.jobs("development", root)))
        self.assertNotEqual(a.seeds, next(panel.jobs("validation", root)).seeds)
        table = panel.calibration(a.source, a.seeds[2:9])
        self.assertEqual(len(table), 7)
        results = panel.replay(table, bytes(30))
        self.assertEqual(len(results), 7)
        self.assertGreater(len(set(results)), 1)

    def test_three_stage_values_and_endpoint_ties(self):
        for task in (*panel.SOURCES, *values.TARGETS):
            for start, n in ((0, 30), (30, 24)):
                for actions in (
                    bytes(n),
                    bytes([2] * n),
                    bytes(i % 3 for i in range(n)),
                ):
                    payoff = values.payoff(task, start, actions)
                    self.assertAlmostEqual(payoff, values.forward(task, start, actions))
        self.assertEqual(values.order((0.0, 0.0, 1.0), (0.0, 1.0, 2.0)), (2, 2))
        self.assertEqual(values.order((0.0, 1.0, 2.0), (2.0, 2.0, 1.0)), (0, 2))

    def test_selection_ignores_unseen_rows_and_rejects_a_changed_choice(self):
        job = panel.Job("reserve", 1, "a", tuple(range(16)))
        batches = panel.calibration(job.source, job.seeds[2:9])
        samples = panel.DRAWS.pack(*panel.replay(batches, bytes(30)))
        record = bytearray()
        for action in range(3):
            unseen = [float(a == action) for a in range(3)]
            record.extend(struct.pack("<162f", *([1.0, 0.0, 0.0] * 30 + unseen * 24)))
            record.extend(samples)
        selected = {("reserve", 336): (0, 0)}
        fit = panel.read_one(
            io.BytesIO(record + b"\x00" + record[: 4 * 162]), job, 0, selected
        )
        self.assertEqual(fit.selected, 0)
        self.assertEqual(fit.actions[2][30:], bytes([2] * 24))
        with self.assertRaisesRegex(ValueError, "source selection mismatch"):
            panel.read_one(io.BytesIO(record + b"\x02"), job, 0, selected)
        record[4 * 162 : 4 * 162 + 8] = struct.pack("<d", 123.0)
        with self.assertRaisesRegex(ValueError, "source sample mismatch"):
            panel.read_one(io.BytesIO(record + b"\x00"), job, 0, selected)

    def test_severe_discordance_is_paired(self):
        self.assertEqual(review.error([1.0, -1.0, 2.0, -2.0], True), 0.0)
        self.assertGreater(review.error([1.0, -1.0, 2.0, -2.0], False), 0.0)
        self.assertEqual(review.exact(0, 0), 1.0)
        self.assertEqual(review.exact(5, 5), 1.0)
        self.assertEqual(review.exact(512, 512), 1.0)
        self.assertEqual(review.exact(0, 6), 1 / 32)
        self.assertEqual(review.exact(12, 2), review.exact(2, 12))
        self.assertAlmostEqual(
            review.exact(2, 12), 2 * sum(math.comb(14, i) for i in range(3)) / 2**14
        )

    def test_adjacent_exchange_includes_double_changes(self):
        for changes in ((), (0,), (1, -1, 2), (1, 2, 2, -1, 0), (2,) * 7):
            outcomes = [
                sum(a * b for a, b in zip(changes, signs, strict=True))
                for signs in itertools.product((-1, 1), repeat=len(changes))
            ]
            expected = sum(abs(v) >= abs(sum(changes)) for v in outcomes) / len(
                outcomes
            )
            self.assertEqual(review.flips(changes), expected)
        with self.assertRaisesRegex(ValueError, "invalid cluster"):
            review.flips([3])

    def test_missing_archive(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "missing transfer records"),
        ):
            review.report(Path(folder))


if __name__ == "__main__":
    unittest.main()
