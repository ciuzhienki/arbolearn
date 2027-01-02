"""Synthetic checks for strict validation and block-level contrasts."""

import unittest

import review as study


def sample(edge, width=2):
    key = "holdout", "cart", 3, "Full", width
    prior = (
        None,
        {"actions": [edge.old, 0], "gaps": [max(0, edge.g), 0]},
        {"actions": [edge.new, 0], "gaps": [max(0, -edge.g), 0]},
    )
    signals = [f"{x if x is not None else 'x'} 0" for x in edge]
    scores = [" ".join([str(10 + a)] * study.STARTS) for a in edge.choices()]
    return key, [*map(str, key), *signals, *scores], prior


class TestReview(unittest.TestCase):
    def test_strict_agreement_and_missing_support(self):
        for u in (0, -1, None):
            edge = study.Edge(0, 1, 1, u, 1)
            self.assertEqual(edge.choices(), (0, 1, 1, 0))
            self.assertFalse(edge.reversed)
        self.assertEqual(study.Edge(0, 1, 0, 1, 1).choices(), (0, 1, 0, 0))
        self.assertTrue(study.Edge(0, 1, 1, -1, -2).reversed)
        self.assertTrue(study.Edge(1, 0, -1, 1, 2).reversed)
        self.assertFalse(study.Edge(1, 0, 0, 1, 2).reversed)

    def test_the_cross_product_can_be_negative(self):
        edge = study.Edge(0, 1, 2, 1, 5)
        squared, noise = edge.errors()
        self.assertEqual((squared, noise), (-3, 8))
        self.assertEqual(squared + noise, ((2 - 1) ** 2 + (2 - 5) ** 2) / 2)

    def test_reversed_pair_uses_the_same_streams_across_widths(self):
        signals, outcomes = {}, {}
        batch = study.parse(*sample(study.Edge(0, 1, 2, -1, None)), signals, outcomes)
        self.assertEqual(len(batch.changed), 1)
        study.parse(*sample(study.Edge(1, 0, -2, 1, None), 4), signals, outcomes)
        with self.assertRaisesRegex(ValueError, "stream contrasts"):
            study.parse(*sample(study.Edge(1, 0, -2, 1, 0), 4), signals, outcomes)

    def test_archived_tables_gaps_and_identical_policies(self):
        key, row, prior = sample(study.Edge(0, 1, 0, 1, 1))
        row[7] = "1e-12 0"
        with self.assertRaisesRegex(ValueError, "training gap"):
            study.parse(key, row, prior, {}, {})
        for index, field in [
            (5, "1 0"),
            (7, "0 0"),
            (8, "nan 0"),
            (9, "0 x"),
            (10, "2 3"),
            (13, " ".join(["10"] * study.STARTS)),
        ]:
            key, row, prior = sample(study.Edge(0, 1, 2, 1, 3))
            row[index] = field
            with self.subTest(index=index), self.assertRaises(ValueError):
                study.parse(key, row, prior, {}, {})

    def test_repeated_starts_do_not_shrink_the_block_error(self):
        blocks = []
        for i in range(8):
            scores = {"positive": [10] * 32, "confirmed": [7 + i] * 32}
            blocks.append(dict.fromkeys(study.packets.VIEWS, study.Batch([], scores)))
        self.assertEqual(
            study.contrast(blocks, "confirmed", "positive"),
            ["+0.500 ± 0.866", 384, 288, "-3.00", "Position 0 0"],
        )


if __name__ == "__main__":
    unittest.main()
