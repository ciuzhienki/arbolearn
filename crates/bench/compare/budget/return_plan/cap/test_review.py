"""Regression checks for clipped paths, frozen roots, and reset exposure."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from attribution import contributions, cross, packet_example, summary
from review import (
    CHANGED,
    FIELDS,
    FIXED,
    SHIFTS,
    WEIGHTS,
    by_horizon,
    cliff_cost,
    decode,
    encode,
    exposure,
    load,
    reset_return,
    summarize,
    verify_choices,
)


def sample():
    policy = "000000000"
    return {
        "seed": 17,
        "trust": 1.0,
        "roots": 1,
        "draws": 128,
        "visits": 128,
        "initial_batches": 1,
        "paths": 64,
        "transitions": 8192,
        **{k: int(k == "s1") for k in WEIGHTS},
        "horizon": 1,
        "cuts": 8,
        **{
            f"{k}_{field}": value
            for k in "am"
            for field, value in (
                ("rows", 128),
                ("batches", 128),
                ("depth", 36),
                ("chance", 0),
            )
        },
        "c_rows": 8,
        "c_batches": 8,
        "c_depth": 1,
        "c_chance": 0,
        **{a: reset_return("Contracts", 17, policy) for a in "AMC"},
        **{"p" + a: policy for a in "AMC"},
        **dict.fromkeys(SHIFTS, 0),
        "evidence": "",
    }


class Review(unittest.TestCase):
    def test_tiny_positive_weight_still_sets_the_cap(self):
        row = sample() | {"s128": 1e-24}
        with self.assertRaises(ValueError):
            decode("Contracts", 17, row, row)
        row.update(horizon=128, cuts=0, c_rows=128, c_batches=128, c_depth=36)
        checked = decode("Contracts", 17, row, row)
        compact = encode(checked) | {k: row[k] for k in FIXED}
        self.assertEqual(checked, decode("Contracts", 17, compact, row, compact=True))
        for change in ({"pA": "M"}, {"noise": 1}, {"c_rows": 127}, {"M": 42}):
            with self.assertRaises(ValueError):
                decode("Contracts", 17, compact | change, row, compact=True)

    def test_exposure_includes_revisits_and_excludes_unreachable_moves(self):
        left = "00000x0x000xx00x"
        self.assertEqual(exposure("Lake", "01" + left[2:], left), 0.0)
        self.assertGreater(exposure("Lake", "1" + left[1:], left), 1.0)
        self.assertEqual(exposure("Contracts", "000000000", "300000000"), 1.0)

    def test_cliff_falls_pay_the_extra_cost_then_reset(self):
        # At the bottom-left corner action two can stay, stay, or fall.
        policy = "2" * 37 + "x" * 11
        cost = cliff_cost(policy, -340.0)
        self.assertAlmostEqual(cost["steps"], 10.0)
        self.assertAlmostEqual(cost["falls"], 10.0 / 3)
        self.assertAlmostEqual(cost["risky_visits"][36], 10.0)
        with self.assertRaises(ValueError):
            cliff_cost(policy, -10.0)

    def test_depth_breakdown_keeps_all_fits_including_unreached_limits(self):
        a, b = sample(), sample()
        b.update(horizon=128, cuts=0, c_rows=128)
        early, late = by_horizon("Contracts", 17, [a, b])
        self.assertEqual((early["hit"], early["saved"]), (1, 120.0))
        self.assertEqual((late["fits"], late["hit"], late["saved"]), (1, 0, 0.0))

    def test_changed_scale_can_flip_tied_leaders_with_identical_values(self):
        evidence = (
            f"0:{1 / math.sqrt(48)}:{2 / math.sqrt(48)}:1:2:"
            "0.6:48:0:48:0:0.2:48:0.8:48:0.8:0.1:16:0:16:0:0.1:16:0:16:0"
        )
        row = sample() | {"evidence": evidence, "noise": 1, "pM": "0", "pC": "1"}
        detail = []
        result = verify_choices("Lake", row, detail)
        self.assertEqual(
            result, dict.fromkeys(CHANGED, 0) | {"noise": 1, "scale_only": 1}
        )
        crossed = cross(detail[0])
        self.assertEqual(crossed["group"], "same")
        self.assertEqual(crossed["MMC"], crossed["CCC"])
        self.assertGreater(crossed["tv"], 0)
        self.assertEqual(crossed["tv_after_scale"], 0)
        for change in (
            {"evidence": ""},
            {"noise": 0},
            {"pC": "2"},
            {"evidence": evidence.replace(":1:2:", ":1:3:")},
            {"evidence": evidence.replace("0.8", "0.5")},
            {"evidence": evidence.replace(":48:", ":49:")},
        ):
            with self.assertRaises(ValueError):
                verify_choices("Lake", row | change)

    def test_every_loss_is_reported_and_the_screen_requires_both_parts(self):
        rows = [sample(), sample()]
        rows[1].update(pC="100000000", C=rows[1]["M"] - 2)
        for r in rows:
            r["changed"] = dict.fromkeys(CHANGED, 0)
        out = {"paired": [], "panels": []}
        summarize("Contracts", 17, rows, out)
        self.assertFalse(out["panels"][0]["pass"])
        first = out["paired"][0]
        self.assertEqual(first["losing_seeds"], "18")
        self.assertEqual((first["downside"], first["exposure"]), (1, 0.5))
        rows[1] = rows[0]
        summarize("Contracts", 17, rows, out)
        self.assertTrue(out["panels"][-1]["pass"])
        rows[0]["c_rows"] = 128
        summarize("Contracts", 17, rows, out)
        self.assertFalse(out["panels"][-1]["pass"])

    def test_losing_the_visit_lead_can_exclude_the_old_winner(self):
        unit = 1 / math.sqrt(48)
        evidence = (
            f"0:{unit}:{unit}:1:1:0.25:48:2:16:2:0.25:16:1:48:1:"
            "0.25:48:0:48:0:0.25:16:0:16:0"
        )
        row = sample() | {
            "pM": "0",
            "pC": "1",
            "evidence": evidence,
            "allocation": 1,
            "moved": 32,
        }
        detail = []
        counts = verify_choices("Lake", row, detail)
        self.assertEqual((counts["lost_lead"], counts["scale_only"]), (1, 0))
        self.assertEqual(detail[0]["C"]["visits"], [16, 48, 48, 16])
        self.assertEqual(detail[0]["M"]["q"], detail[0]["C"]["q"])
        self.assertEqual(cross(detail[0])["blocked_m_to_c"], "visits")
        with self.assertRaises(ValueError):
            verify_choices("Lake", row | {"moved": 31})

    def test_strict_dominance_and_two_changed_roots_in_one_fit(self):
        common = {"play_scale": 1, "visits": [48, 48, 16, 16]}
        row = cross(
            {
                "state": 0,
                "prior": [0.4, 0.3, 0.2, 0.1],
                "M": common | {"played": 0, "q": [2, 1, 0, 0]},
                "C": common | {"played": 1, "q": [1, 2, 0, 0]},
            }
        )
        self.assertEqual(row["blocked_m_to_c"], "dominated")
        self.assertEqual(row["blocked_c_to_m"], "")
        self.assertEqual((row["MMC"], row["MCM"]), (0, 1))
        self.assertGreater(row["tv_after_scale"], 0)
        first = row | {"seed": 8, "contribution": -1}
        second = first | {"state": 1, "contribution": 0.5}
        info = summary([first, second], 4)
        self.assertEqual((info["changed_fits"], info["changed_roots"]), (1, 2))
        self.assertEqual(info["miss"], {"roots": 2, "mean": -0.125})

    def test_state_contributions_follow_the_candidate_policy(self):
        stuck = "2" * 37 + "x" * 11
        leave = "2" * 24 + "3" + "2" * 11 + "3" + "x" * 11
        delta = reset_return("Cliff", 17, leave) - reset_return("Cliff", 17, stuck)
        parts = contributions(stuck, leave)
        self.assertGreater(parts[24], 0)
        self.assertAlmostEqual(parts[24] + parts[36], delta)
        reverse = contributions(leave, stuck)
        self.assertEqual(reverse[24], 0)
        self.assertAlmostEqual(reverse[36], -delta)

    def test_only_the_capped_packet_misses_the_rare_outcome(self):
        result = packet_example()
        serial = {"counts": [47, 15, 1], "q0": "0", "played": 0}
        self.assertEqual(result["1"], {"M": serial, "C": serial})
        self.assertEqual(result["4"]["M"], serial)
        self.assertEqual(
            result["4"]["C"], {"counts": [47, 16, 0], "q0": "-63/8128", "played": 1}
        )
        rare = result["before_rare_outcome"]
        self.assertEqual(rare["counts"], (34, 12, 0))
        self.assertEqual(rare["M"], {"root": [47, 49], "offered": [2, 0, 1]})
        self.assertEqual(rare["C"], {"root": [47, 47], "offered": [2, 0, 0]})

    def test_reject_missing_duplicate_or_unlabelled_fits(self):
        header = "cap,task," + ",".join(FIELDS) + "\n"
        values = sample()
        row = "cap,Contracts," + ",".join(str(values[k]) for k in FIELDS) + "\n"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trial.log"
            for report in (row, header + row, header + row * 2):
                path.write_text(report)
                with self.assertRaises(ValueError):
                    load(path, 17)


if __name__ == "__main__":
    unittest.main()
