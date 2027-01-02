"""Test sample units and balanced clocks without an engine or saved games."""

import unittest

from costs import METHODS, PASSES, summarize
from inference import contrast, game_means, interval, probability


class InferenceTests(unittest.TestCase):
    def test_games_not_packets(self):
        rows = []
        for i in range(32):
            for phase in ("early", "middle", "late"):
                rows.append(
                    {
                        "group": "a" + str(i // 16),
                        "game": i % 16,
                        "phase": phase,
                        "anchor": {"loss": 1.0},
                        "rotations": {"loss": 0.0 if i < 23 else 1.0 - 5e-13},
                    }
                )
        stats = contrast("a", rows, "rotations", "anchor")
        self.assertEqual(stats["wins"], 23)
        self.assertEqual(stats["ties"], 9)
        self.assertLessEqual(stats["adjusted"], 0.05)
        self.assertGreater(probability(22, 32) * 4, 0.05)
        self.assertEqual(interval([0.5] * 32), (0.5, 0.5))
        for wrong in (rows[1:], rows + rows[:1], rows[:-3]):
            with self.assertRaises(ValueError):
                game_means(wrong, "rotations")

    def test_warm_clocks(self):
        rows = []
        for r in range(PASSES):
            seq = METHODS[r // 2 :] + METHODS[: r // 2]
            for j, m in enumerate(seq[::-1] if r % 2 else seq):
                rows.append(f"{r} {j} {m} 30 1.5")
        data = {
            "machine": "host",
            "reader": "0" * 64,
            "compiler": "rustc",
            "affinity": [5],
            "passes": rows,
            "latency": [str([i] * len(METHODS)) for i in (2, 1, 4)],
        }
        expected = dict.fromkeys(METHODS, 1.5)
        for result in summarize(data, 3, expected):
            self.assertEqual(result["mean_median_ns"], 10.0)
            self.assertEqual(result["p50_ns"], 2)
            self.assertEqual(result["p99_ns"], 4)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            summarize(data, 3, expected)


if __name__ == "__main__":
    unittest.main()
