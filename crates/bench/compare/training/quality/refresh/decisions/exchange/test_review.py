"""Checks on exchanged schedules, policy readouts and block-level inference."""

import csv
import hashlib
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import review as r


class Exchange(unittest.TestCase):
    def test_commitment_and_disjoint_seed_ranges(self):
        def parse(bases, digest=None):
            raw = "".join(
                "\t".join([name, *map(str, group), "64"]) + "\n"
                for name, group in zip(r.PANELS, (bases[:4], bases[4:]), strict=True)
            ).encode()
            with (
                patch.object(Path, "read_bytes", return_value=raw),
                patch.object(
                    Path,
                    "read_text",
                    return_value=digest or hashlib.sha256(raw).hexdigest(),
                ),
            ):
                return r.seeds()

        bases = [10**12 + i * 10000 for i in range(8)]
        self.assertEqual(parse(bases)[1], ("b", tuple(bases[4:]), 64))
        with self.assertRaisesRegex(ValueError, "commitment"):
            parse(bases, "bad")
        for bad in (bases[0], bases[-1] + 1, 9 * 10**12):
            with self.assertRaisesRegex(ValueError, "seed base"):
                parse([*bases[:-1], bad])

    def test_swap_must_use_peer_clock_and_preserve_prefixes(self):
        def arm(period):
            return {
                "copies": list(range(period, r.END + 1, period)),
                "unstable": [0] * 192,
                "scores": [[t, 0, [0]] for t in r.STEPS],
            }

        arms = {"stable": arm(14), "swap": arm(28), "14": arm(14), "28": arm(28)}
        partner = arm(28)["copies"]
        r.check_clocks(arms, partner, 3)
        with self.assertRaisesRegex(ValueError, "swap schedule"):
            r.check_clocks(arms, arm(14)["copies"], 3)
        arms["28"]["unstable"][1] = 1
        with self.assertRaisesRegex(ValueError, "probe prefix"):
            r.check_clocks(arms, partner, 3)
        arms["28"] = arm(28)
        arms["14"]["scores"][-1][2] = [1]
        with self.assertRaisesRegex(ValueError, "prediction prefix"):
            r.check_clocks(arms, partner, 3)
        arms["14"]["unstable"].pop()
        with self.assertRaisesRegex(ValueError, "probe counts"):
            r.check_clocks(arms, partner, 3)

    def test_time_averages_policies_but_average_uses_q_then_legal_order(self):
        edges, live, _ = r.oracle("cliff")
        legal = [[3, 1, 2, 0] if m else [] for m in edges]
        n = len(live)
        scores = [[t, i, [0, 1, 0, 0] * n] for i, t in enumerate(r.STEPS)]
        scores[-1][2] = [8, 0, 0, 0] * n
        arm = {"copies": [r.END - 7], "scores": scores}
        result = r.readouts("cliff", arm, legal)
        first = r.score("cliff", (1,) * n)["mean"]
        last = r.score("cliff", (3,) * n)["mean"]
        self.assertNotEqual(first, last)
        self.assertEqual(result["final"]["mean"], last)
        self.assertEqual(result["average"]["mean"], last)
        self.assertAlmostEqual(result["time"]["mean"], (first * 8 + last) / 9)
        self.assertEqual(result["time"]["end_age"], 7)
        self.assertEqual(result["time"]["late_huber"], 4)
        self.assertEqual(result["final"]["late_huber"], 8)
        scores[-1][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "late loss"):
            r.readouts("cliff", arm, legal)

    def test_paired_standard_error_and_ties(self):
        def pair(a, b):
            return ({"mean": a}, {"mean": b})

        left = [pair(3, -1), pair(4, -4)]
        right = [pair(0, 0)] * 2
        self.assertEqual(r.difference(left, right), (0.5, 0.5, 1, 1, 0, 2, 0, 2))
        self.assertEqual(r.counts([1e-10, -1e-10, 2e-10, -2e-10]), (1, 2, 1))
        with self.assertRaises(ValueError):
            r.difference(left, right[:1])

    def test_nine_intervals_require_positive_effect_on_both_panels(self):
        records = {}
        for task in r.BATCH:
            for readout in r.READOUTS:
                for clock in r.CLOCKS:
                    pooled = []
                    for panel in r.PANELS:
                        means = {
                            "stable": 1,
                            "swap": 1.01 if panel == "b" else 0,
                            "14": 0,
                            "28": 1,
                        }
                        block = ({"mean": means[clock]},) * 2
                        records[panel, task, readout, clock] = [block] * 64
                        pooled.extend([block] * 64)
                    records["both", task, readout, clock] = pooled
        with redirect_stdout(io.StringIO()) as out:
            r.report(records)
        rows = list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))
        self.assertEqual(len(rows), 108)
        self.assertEqual(
            sum(bool(row[f"vs_{ref}_lower"]) for ref in r.REFERENCES for row in rows), 9
        )
        for row in rows:
            if row["vs_swap_lower"]:
                self.assertEqual(
                    (row["panel"], row["readout"], row["clock"]),
                    ("both", "time", "stable"),
                )
                self.assertGreater(float(row["vs_swap_lower"]), 0)
                self.assertEqual(row["vs_swap_improves"], "0")
                self.assertEqual(row["vs_14_improves"], "1")
                self.assertEqual(row["vs_28_improves"], "0")
                self.assertEqual(row["vs_14_block_wins"], "128")
                self.assertEqual(row["vs_14_wins"], "256")
        self.assertAlmostEqual(r.Z, 2.7729212946)


if __name__ == "__main__":
    unittest.main()
