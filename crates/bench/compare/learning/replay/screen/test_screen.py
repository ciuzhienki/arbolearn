"""Boundary, rounding, accounting, and archive checks."""

import math
import unittest

import screen
import traces
import witness


def panel(plain, challenger, low, high, pick):
    return [
        {
            "direct_reward": x,
            "search_reward": y,
            "lower": low,
            "upper": high,
            "pick": pick,
        }
        for x, y in zip(plain, challenger, strict=True)
    ]


class Selection(unittest.TestCase):
    def test_equality_favors_first_even_before_first_challenger(self):
        rows = panel([1] * 32, [1] * 32, 0, 1, 0)
        stop = screen.choose(rows, "initial", "direct")
        self.assertEqual((stop["direct"], stop["search"], stop["pick"]), (32, 0, 0))

    def test_strict_challenger(self):
        rows = panel([0] * 32, [0] * 7 + [1] * 25, 0, 1, 1)
        self.assertEqual(screen.choose(rows, "initial", "direct_both")["search"], 8)
        self.assertEqual(screen.choose(rows, "initial", "direct")["search"], 32)

    def test_round_mean_only_at_end(self):
        up = math.nextafter(1, 2)
        half = panel([1] * 32, [up] * 16 + [1] * 16, 1, up, 0)
        above = panel([1] * 32, [up] * 17 + [1] * 15, 1, up, 1)
        for rule in screen.CASES:
            self.assertEqual(screen.choose(half, "initial", rule)["pick"], 0)
            self.assertEqual(screen.choose(above, "initial", rule)["pick"], 1)

    def test_unread_outcome_cannot_change_a_valid_certificate(self):
        a = panel([0] * 32, [1] * 32, 0, 1, 1)
        b = panel([0] * 32, [1] + [0] * 31, 0, 1, 1)
        self.assertEqual(
            screen.choose(a, "initial", "direct_both"),
            screen.choose(b, "initial", "direct_both"),
        )
        b[-1]["search_reward"] = 2
        with self.assertRaises(AssertionError):
            screen.choose(b, "initial", "direct_both")


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = list(traces.records(traces.ARCHIVE / "screen/evidence.jsonl"))

    def test_no_omitted_seed_or_changed_winner(self):
        self.assertEqual(len(self.data), 51)
        for r, prior in self.data:
            self.assertEqual(
                [m["pick"] for m in traces.flatten(r)], [prior["pick"]] * 4
            )

    def test_reductions_retain_singleton_paths_in_the_archive(self):
        for r, _ in self.data:
            ordinary = r["widths"][1]
            for mode in r["explicit"]:
                for arm in traces.ARMS:
                    self.assertTrue(mode[arm] == ordinary[arm])

    def test_equal_scores_can_mask_either_ranking(self):
        probes = [
            q for r, _ in self.data for q in witness.probes(r, list(witness.changes(r)))
        ]
        self.assertEqual([x["exact_gap"] > 0 for x in probes], [False, True, False])
        for row in probes:
            self.assertTrue(row["all_reduced_single"] and row["stable_multi"])
            self.assertNotEqual(row["batch_gap"] == 0, row["single_gap"] == 0)

    def test_different_actions_can_give_same_step_count(self):
        changes = [
            d for r, _ in self.data for d in witness.changes(r) if d["from"] == "wide"
        ]
        self.assertEqual([x["seed"] for x in changes], [9452831, 9453170, 9453396])
        self.assertEqual(
            [(x["a_steps"], x["b_steps"]) for x in changes],
            [(500, 347), (500, 500), (56, 54)],
        )

    def test_keep_ties_and_partial_savings(self):
        for seed, expected in [
            (9452605, (32, 32)),
            (9452831, (32, 10)),
            (9453396, (32, 13)),
        ]:
            record = next(
                r for r, _ in self.data if r["task"] == "cartpole" and r["seed"] == seed
            )
            single = record["widths"][1]
            rows = [
                dict(zip(traces.HEADER, row, strict=True))
                for row in traces.rows(record, single, None)
            ]
            stop = screen.choose(rows, "initial", "direct_both")
            self.assertEqual((stop["direct"], stop["search"]), expected)


if __name__ == "__main__":
    unittest.main()
