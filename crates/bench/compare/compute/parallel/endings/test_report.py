"""Synthetic scores and legal board fragments. No measurement files required."""

import unittest

if __package__:
    from . import report
else:
    import report


class Scores(unittest.TestCase):
    def test_white_uses_second_coordinate_even_when_black_prefers_the_other_move(self):
        out = {
            "value": [0.25, -0.25],
            "policy_value": [-0.25, 0.25],
            "qvalues": [0.5, -0.5, -0.5, 0.5],
            "improved": [0.25, 0.75],
        }
        q, pi = report.scores((1, 16, 1, 0), out, {0, 1})
        self.assertEqual(q, {0: -0.5, 1: 0.5})
        self.assertEqual(report.maxima(q, q), {1})
        self.assertEqual(pi, {0: 0.25, 1: 0.75})
        for bad, reason in [
            ({"qvalues": [0.5, -0.5, 0.5, 0.5]}, "opposite"),
            ({"policy_value": [0.25, -0.25]}, "policy value"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                report.scores((1, 16, 1, 0), out | bad, {0, 1})

    def test_separate_stages_of_loss(self):
        for visits, stage in [
            ([0, 4, 4], "coverage"),
            ([1, 4, 4], "outside"),
            ([3, 4, 1], "runner"),
            ([4, 4, 1], "within"),
        ]:
            labels = {0: 1, 1: -1, 2: -1}
            r, reads = report.diagnose(
                labels,
                visits,
                1,
                {0: 0.75, 1: 0.5, 2: 0.5},
                {0: 0.6, 1: 0.2, 2: 0.2},
                dict.fromkeys(labels, report.UNKNOWN),
                0,
            )
            self.assertEqual((r["loss"], r["severe"], r[stage]), (2, 1, 2))
            self.assertEqual(
                sum(r[k] for k in ("coverage", "outside", "runner", "within")), 2
            )
            self.assertEqual(reads["mode"], 0)
            self.assertEqual(reads["q"], 0 if visits[0] else 1)
            self.assertEqual(r["q_tie"], not visits[0])

    def test_tied_leaders_can_both_lose(self):
        labels = {0: -1, 1: -1, 2: 1}
        r, reads = report.diagnose(
            labels,
            [7, 7, 1],
            1,
            {0: 0.5, 1: 0.5, 2: -0.5},
            {0: 0.4, 1: 0.6, 2: 0.0},
            dict.fromkeys(labels, report.UNKNOWN),
            0,
        )
        self.assertEqual(
            (r["tied_below_best"], r["zero_mass"], r["q_same_loss"]), (1, 1, 1)
        )
        self.assertEqual((reads["q"], reads["mode"], r["q_loss"]), (0, 1, 2))

    def test_exact_interval_certifies_or_refutes(self):
        labels = {0: 0, 1: -1}
        for chosen, outcome in ((0, "certified"), (1, "refuted")):
            r, _ = report.diagnose(
                labels,
                [2, 2],
                chosen,
                {0: 0.0, 1: 0.5},
                {0: 0.125, 1: 0.875},
                {0: (0, 0), 1: (-1, -1)},
                1,
            )
            self.assertEqual(r[outcome], 1)
            self.assertEqual((r["fixed_decisive"], r["fixed_wrong_sign"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "outside recorded"):
            report.diagnose(
                labels, [2, 2], 0, labels, labels, {0: (1, 1), 1: (-1, -1)}, 1
            )


class Evidence(unittest.TestCase):
    def test_unseen_edge_stays_unknown_even_for_an_immediate_win(self):
        root = (1, 2, 1, 0)
        self.assertEqual(report.evidence(root, {}), {2: (-1, 1)})
        self.assertEqual(report.evidence(root, {0: (root, 2, True)}), {2: (1, 1)})
        with self.assertRaisesRegex(ValueError, "terminal flag"):
            report.evidence(root, {0: (root, 2, False)})

    def test_two_passes_and_ambiguous_continuation(self):
        root = (3, 1 << 63, 0, 0)
        other = (1 << 63, 3, 1, 1)
        path = {0: (root, 64, False), 1: (other, 64, True)}
        self.assertEqual(report.evidence(root, {0: path[0]}), {64: (-1, 1)})
        self.assertEqual(report.evidence(root, path), {64: (1, 1)})
        with self.assertRaisesRegex(ValueError, "unreachable"):
            report.evidence(root, {1: path[1]})


if __name__ == "__main__":
    unittest.main()
