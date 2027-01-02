"""Archive and decision checks using artificial records and hand endpoints."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from archive import digest, verify
from catalog import COMPARISONS, NAMES, PHASES
from collect import collect
from decision import qualify
from review import combined
from test_overlap import hand


def fixture(phase):
    n, domain = PHASES[phase]
    pairs = {"passive": [], "active": []}
    for scope, i, j in COMPARISONS:
        row = {"candidate": NAMES[i], "other": NAMES[j]}
        if phase == "dev":
            row.update(ceiling_exact="1/100", exclude_for_budget_ceiling=False)
        else:
            row.update(
                intervals_exact=[["1/100", "1"], ["-1", "1/40"], ["-1", "1/400"]],
                pair_limits_met=True,
            )
        pairs[scope].append(row)
    return {
        "phase": phase,
        "domain": domain.decode(),
        "blocks": n,
        "comparisons": pairs,
        **{
            k: phase
            for k in ("key_sha256", "words_sha256", "receipt_sha256", "ticks_sha256")
        },
    }


def passive(items):
    return next(row for row in items if row["access"] == "passive")


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.dev = fixture("dev")
        self.main = fixture("main")

    def test_require_every_comparator(self):
        self.assertFalse(any(row["eligible"] for row in qualify(self.dev)))
        rows = qualify(self.dev, self.main)
        self.assertEqual(sum(row["eligible"] for row in rows), 1)
        self.assertTrue(passive(rows)["eligible"])
        self.assertEqual(sum(row["pair_ceiling"] for row in rows), 2)
        self.assertEqual(sum(row["mirror_power_ceiling"] for row in rows), 4)
        old = self.main["comparisons"]["passive"][1]
        old["intervals_exact"][0][0] = "1/200"
        with self.assertRaises(ValueError):
            qualify(self.dev, self.main)
        old["pair_limits_met"] = False
        result = passive(qualify(self.dev, self.main))
        self.assertEqual(result["reason"], "main_limits")
        self.assertEqual(result["main_blockers"], [old["other"]])
        self.main["comparisons"]["passive"].pop(1)
        with self.assertRaises(ValueError):
            qualify(self.dev, self.main)
        self.dev["comparisons"]["active"].append(self.dev["comparisons"]["active"][0])
        with self.assertRaises(ValueError):
            qualify(self.dev)

    def test_development_block_cannot_be_reversed(self):
        old = self.dev["comparisons"]["passive"][0]
        old.update(ceiling_exact="1/201", exclude_for_budget_ceiling=True)
        result = passive(qualify(self.dev, self.main))
        self.assertEqual(result["reason"], "development_ceiling")
        self.assertEqual(result["development_blockers"], [old["other"]])
        # The upper endpoint must fall strictly below the threshold to block.
        old.update(ceiling_exact="1/200", exclude_for_budget_ceiling=False)
        self.assertTrue(passive(qualify(self.dev, self.main))["eligible"])
        cheap = self.dev["comparisons"]["passive"][-1]
        self.assertEqual(cheap["other"], "Cheap")
        cheap["ceiling_exact"] = "0"
        self.assertTrue(passive(qualify(self.dev, self.main))["eligible"])

    def test_read_dev_before_main(self):
        old = self.dev["comparisons"]["passive"][0]
        old.update(ceiling_exact="1/400", exclude_for_budget_ceiling=True)
        with (
            patch("review.source_id", return_value="fixed"),
            patch("review.review", return_value=self.dev) as check,
        ):
            with self.assertRaisesRegex(ValueError, "ruled out"):
                combined("main", ("", 1, 2, 3, ""), ("", 0, 2, 4, ""))
            check.assert_called_once_with("dev", "", 0, 2, 4, "")
            for prior in (None, ("", 1, 2, 4, ""), ("", 0, 2, 3, "")):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    combined("main", ("", 1, 2, 3, ""), prior)

    def test_repeated_streams(self):
        for field in ("key_sha256", "words_sha256", "ticks_sha256", "receipt_sha256"):
            altered = {**self.main, field: self.dev[field]}
            with self.assertRaisesRegex(ValueError, field):
                qualify(self.dev, altered)

    def test_combined_hand_replay(self):
        # Inject only short, deterministic hand inputs. Never issue a key.
        binary = Path(os.environ.get("OVERLAP_BIN", "./overlap"))
        samples = {"dev": hand(0) + hand(1), "main": hand(1) + hand(0)}
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            args = {}
            for phase, words in samples.items():
                folder = Path(tmp) / phase
                meta = collect(binary, words, 2, folder, 1)
                args[phase] = (
                    phase,
                    phase,
                    meta["executable_sha256"],
                    digest((folder / "run.json").read_bytes()),
                    folder,
                )

            def replay(phase, key, commitment):
                self.assertEqual(str(key), phase)
                self.assertEqual(commitment, phase)
                return samples[phase]

            with (
                patch("review.committed_words", side_effect=replay),
                patch.dict(PHASES, {k: (2, v[1]) for k, v in PHASES.items()}),
            ):
                result = combined("main", args["main"], args["dev"])
            self.assertEqual(result["ticks_checked"], 7680)
            self.assertEqual(result["development_check"]["ticks_checked"], 7680)
            self.assertEqual(len(result["budget_decisions"]), 5)
            self.assertFalse(any(v["eligible"] for v in result["budget_decisions"]))
            self.assertEqual(len(result["source_lock_sha256"]), 64)

    def test_verify_receipt(self):
        binary = Path(os.environ.get("OVERLAP_BIN", "./overlap"))
        words = hand(1) + hand(0)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            folder = Path(tmp) / "run"
            doc = collect(binary, words, 2, folder, 2)
            data = folder / "scores.bin"
            log = folder / "run.json"
            clock = folder / "00.time"
            exe = digest(binary.read_bytes())
            sha = digest(log.read_bytes())
            verified, actual = verify(folder, 2, words, exe, sha)
            self.assertEqual(verified, data.read_bytes())
            self.assertEqual(actual, doc)
            for w, b, r in (
                (words, b"0".hex() * 32, sha),
                (words[::-1], exe, sha),
                (words, exe, "bad"),
            ):
                with self.assertRaises(ValueError):
                    verify(folder, 2, w, b, r)
            for path, alt in (
                (log, json.dumps({**doc, "wall_ns": 0}).encode()),
                (log, b'{"blocks":2,' + log.read_bytes()[1:]),
                (clock, clock.read_bytes().replace(b"blocks\t0\t1", b"blocks\t2\t1")),
                (data, verified[::-1]),
                (data, verified[:-1]),
            ):
                original = path.read_bytes()
                path.write_bytes(alt)
                with self.assertRaises(ValueError):
                    verify(folder, 2, words, exe, digest(log.read_bytes()))
                path.write_bytes(original)
            (folder / "extra.time").write_bytes(clock.read_bytes())
            with self.assertRaises(ValueError):
                verify(folder, 2, words, exe, sha)


if __name__ == "__main__":
    unittest.main()
