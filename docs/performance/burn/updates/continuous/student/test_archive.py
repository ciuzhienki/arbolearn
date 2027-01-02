"""Check the offline audit against damaged separate and interleaved runs."""

import unittest

import archive


class Audit(unittest.TestCase):
    def setUp(self):
        self.load(47)

    def load(self, trial):
        self.files = {
            k: (archive.HERE / f"{k}{trial}.csv").read_bytes()
            for k in ("run", "blocks")
        }
        (self.run,) = archive.decode(self.files["run"])
        self.blocks = archive.decode(self.files["blocks"])

    def changed(self):
        # Recompute the outer checksum to reach the independent protocol checks.
        data = archive.encode(self.blocks)
        metadata = self.run | {"blocks_sha256": archive.digest(data)}
        return archive.replay({"run": archive.encode([metadata]), "blocks": data})

    def test_replay_keeps_uncovered_pairs_and_empty_selections(self):
        files = archive.statistics(
            archive.replay(self.files), self.run["summary_sha256"]
        )
        for name, data in files.items():
            self.assertEqual(data, (archive.HERE / f"{name}47.csv").read_bytes())
        pairs = archive.decode(files["pairs"])
        self.assertEqual(len(pairs), 48)
        self.assertEqual(sum(r["covered"] == "True" for r in pairs), 16)
        self.assertEqual(sum(r["within_5pct"] == "True" for r in pairs), 9)
        for row in pairs:
            self.assertEqual(row["pair_spread"] == "", row["covered"] == "False")
        summary = archive.decode(files["summary"])
        empty = [row for row in summary if row["pairs"] == "0"]
        self.assertTrue(empty)
        for row in empty:
            self.assertEqual((row["median_ratio"], row["p95_ratio"]), ("", ""))

    def test_wrong_pair_order_or_incomplete_matrix(self):
        self.blocks[0]["order"] = "1"
        with self.assertRaisesRegex(ValueError, "order"):
            self.changed()
        self.blocks.pop()
        with self.assertRaisesRegex(ValueError, "matrix"):
            self.changed()

    def test_reject_missing_fit_and_changed_duration(self):
        block = self.blocks[0]
        times = block["times_ns"].split()
        block["times_ns"] = " ".join(times[:-1])
        with self.assertRaisesRegex(ValueError, "invalid_step_times"):
            self.changed()
        times[0] = str(int(times[0]) - 1)
        block["times_ns"] = " ".join(times)
        with self.assertRaisesRegex(ValueError, "different full fit summary"):
            archive.statistics(self.changed(), self.run["summary_sha256"])

    def test_invalid_clock_cannot_qualify_as_steady(self):
        block = next(b for b in self.blocks if b["issues"] == "long_gap")
        block.update(issues="", covered="True")
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.changed()

    def test_steady_blocks_can_have_a_large_combined_spread(self):
        def readings(mhz):
            return {
                "covered": True,
                **dict.fromkeys(
                    ["sm_mhz_before", "sm_mhz_after", "sm_mhz_min", "sm_mhz_max"], mhz
                ),
            }

        a, b = readings(950), readings(1000)
        self.assertEqual(archive.spread([a]), 0.0)
        self.assertEqual(archive.spread([a, b]), 0.05)
        self.assertGreater(archive.spread([readings(949), b]), 0.05)
        self.assertIsNone(archive.spread([a, {"covered": False}]))

    def test_setup_and_warmup_are_outside_measured_windows(self):
        self.run["warmup_ms"] = "2200"
        with self.assertRaisesRegex(ValueError, "warmup"):
            self.changed()
        self.run["warmup_ms"] = "350"
        self.blocks[1]["capture_ns"] = "1"
        with self.assertRaisesRegex(ValueError, "invalid fit metadata"):
            self.changed()

    def test_shared_windows_count_once_without_individual_clocks(self):
        self.load(53)
        rows = archive.replay(self.files)
        tables = archive.statistics(rows, self.run["summary_sha256"])
        for name, data in tables.items():
            self.assertEqual(data, (archive.HERE / f"{name}53.csv").read_bytes())
        pairs = archive.decode(tables["pairs"])
        self.assertEqual(len(pairs), 48)
        self.assertEqual(sum(p["covered"] == "True" for p in pairs), 42)
        for arm, covered, matched in (("True", 20, 19), ("False", 22, 21)):
            first = [p for p in pairs if p["recorded_first"] == arm]
            self.assertEqual(len(first), 24)
            self.assertEqual(sum(p["covered"] == "True" for p in first), covered)
            self.assertEqual(sum(p["within_5pct"] == "True" for p in first), matched)
        for p, a, b in zip(pairs, rows[::2], rows[1::2], strict=True):
            self.assertEqual(p["interleaved"], "True")
            self.assertEqual((p["eager_spread"], p["recorded_spread"]), ("", ""))
            self.assertEqual(p["pair_spread"] == "", p["covered"] == "False")
            elapsed = a["end_unix_ns"] - a["start_unix_ns"]
            used = sum(a["times_ns"] + b["times_ns"])
            self.assertEqual(int(p["window_ns"]), elapsed)
            self.assertEqual(int(p["outside_fit_ns"]), elapsed - used)

    def test_shared_pair_requires_the_same_window_warmup_and_clock_evidence(self):
        self.load(53)
        for key, problem in (
            ("start_unix_ns", "invalid_interleaved_pair"),
            ("end_unix_ns", "invalid_interleaved_pair"),
            ("warmups", "invalid_interleaved_pair"),
            ("max_gap_ns", "shared clock evidence"),
            ("missing_mhz", "shared clock evidence"),
            ("order", "unexpected fit or order"),
        ):
            with self.subTest(field=key):
                original = self.blocks[1][key]
                self.blocks[1][key] = str(int(original) + 1)
                with self.assertRaisesRegex(ValueError, problem):
                    self.changed()
                self.blocks[1][key] = original
        self.blocks[1]["interleaved"] = "False"
        with self.assertRaisesRegex(ValueError, "mixed fit protocols"):
            self.changed()

    def test_missing_shared_read_invalidates_both_sides(self):
        self.load(53)
        for row in self.blocks[:2]:
            row.update(missing_mhz="1", sm_mhz_before="")
        with self.assertRaisesRegex(ValueError, "inconsistent coverage"):
            self.changed()
        for row in self.blocks[:2]:
            row.update(covered="False", issues="missing_mhz")
        a, b = self.changed()[:2]
        self.assertFalse(a["clocks"]["covered"])
        self.assertEqual(a["clocks"], b["clocks"])
        self.assertIsNone(archive.spread([a["clocks"], b["clocks"]]))

    def test_window_must_cover_both_duration_vectors(self):
        self.load(53)
        pair = self.blocks[:2]
        longest = max(sum(map(int, b["times_ns"].split())) for b in pair)
        for row in pair:
            row["end_unix_ns"] = str(int(row["start_unix_ns"]) + longest)
        with self.assertRaisesRegex(ValueError, "window_shorter_than_steps"):
            self.changed()

    def test_drift_uses_adjacent_responses_in_either_order(self):
        def arm(recorded, early, late):
            return {
                "recorded": recorded,
                "times_ns": [early] * 32 + [late] * 32,
                "start_unix_ns": 100,
                "end_unix_ns": 11_720,
            }

        a, b = arm(True, 20, 40), arm(False, 200, 100)
        stats = archive.shared_window(a, b)
        self.assertEqual(stats, archive.shared_window(b, a))
        self.assertEqual(stats["outside_fit_ns"], 100)
        self.assertEqual(stats["adjacent_median_ratio"], 0.25)
        self.assertEqual(stats["eager_late_over_early"], 0.5)
        self.assertEqual(stats["recorded_late_over_early"], 2)
        self.assertEqual(stats["adjacent_late_over_early"], 4)


if __name__ == "__main__":
    unittest.main()
