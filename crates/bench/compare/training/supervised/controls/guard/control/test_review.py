"""Exercise archive integrity and signs of the paired timing statistics."""

import json
import lzma
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from controls.guard.control import review
from controls.guard.control.qa_rolling import encoded


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = lzma.decompress(review.ARCHIVE.read_bytes())

    def test_process_ranks_and_ratio_direction(self):
        groups = review.restore(self.data)
        for trials in groups.values():
            self.assertEqual(sum(r["order"][0] == "reference" for r in trials), 3)
        rows = next(iter(groups.values()))
        for row in rows:
            for i, arm in enumerate(review.ARMS):
                row[arm]["fit"]["times_ns"] = [
                    j * (2 - i) * 1000 for j in range(41, 0, -1)
                ]
        stats = review.qa.summarize(rows)
        self.assertEqual(stats["p50"]["ms"], [0.042, 0.021])
        self.assertEqual(
            stats["p95"], {"ms": [0.078, 0.039], "paired": 0.5, "lower": 6}
        )

    def test_missing_pair_and_altered_weight(self):
        lines = self.data.splitlines()
        with self.assertRaises(ValueError):
            review.restore(b"\n".join(lines[:-1]))
        row = json.loads(lines[1])
        weights = row["candidate"]["weights"]
        bits = weights["target"]
        weights["target"] = f"{int(bits[:2], 16) ^ 1:02x}" + bits[2:]
        lines[1] = encoded(row)
        with self.assertRaisesRegex(ValueError, "different reconstructed trial"):
            review.restore(b"\n".join(lines))

    def test_policy_mismatch_blocks_timing_even_with_updated_digest(self):
        meta, first, *rest = self.data.splitlines()
        row = json.loads(first)
        row[row["order"][-1]]["change"]["states"] = [{"state": 1}]
        metadata = json.loads(meta)
        packed = encoded(row)
        metadata["trials"][0] = review.qa.digest(review.unpack(row))
        with self.assertRaisesRegex(ValueError, "policy or MDP score changed"):
            review.restore(b"\n".join([encoded(metadata), packed, *rest]))


if __name__ == "__main__":
    unittest.main()
