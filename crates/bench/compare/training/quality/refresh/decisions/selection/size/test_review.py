"""Test the fixed reference, snapshot spacing, and pooled comparisons."""

import csv
import hashlib
import io
import json
import lzma
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

import review as r
from training.quality.refresh.decisions.selection.single import review as single


class Size(unittest.TestCase):
    def test_published_means_and_ties(self):
        with (r.HERE.parent / "summary.tsv").open(newline="") as src:
            rows = list(csv.DictReader(src, delimiter="\t"))
        fixed = r.fixed_steps(rows)
        self.assertEqual(
            [
                fixed[t, loss]
                for t in ("cliff", "lake", "inventory")
                for loss in r.LOSSES
            ],
            [1152, 1408, 1408, 1536, 512, 512],
        )
        for row in rows:
            if row["readout"] in ("768", "1408"):
                row["mean"] = "20"
        self.assertEqual(set(r.fixed_steps(rows).values()), {1408})
        with self.assertRaisesRegex(ValueError, "checkpoints"):
            r.fixed_steps(row for row in rows if row["readout"] != "512")
        with self.assertRaisesRegex(ValueError, "historical mean"):
            r.fixed_steps(rows * 2)

    def test_disjoint_ranges_and_commitment(self):
        def parse(bases, digest=None):
            raw = f"a\t{bases[0]}\t{bases[1]}\t128\nb\t{bases[2]}\t{bases[3]}\t128\n".encode()
            with (
                patch.object(Path, "read_bytes", return_value=raw),
                patch.object(
                    Path,
                    "read_text",
                    return_value=digest or hashlib.sha256(raw).hexdigest(),
                ),
            ):
                return r.panels()

        bases = [10**13 + 10000 * i for i in range(4)]
        self.assertEqual(parse(bases)[0], ("a", *bases[:2], 128))
        for bad in (bases[0], bases[-1] + 1, 9 * 10**13):
            with self.assertRaisesRegex(ValueError, "seed base"):
                parse([*bases[:3], bad])
        with self.assertRaisesRegex(ValueError, "commitment"):
            parse(bases, "bad")

    def test_spacing_and_legal_order(self):
        self.assertEqual(r.WINDOWS["two"], (512, 1536))
        self.assertEqual(r.WINDOWS["three"], (512, 1024, 1536))
        self.assertEqual(r.WINDOWS["five"], (512, 768, 1024, 1280, 1536))
        self.assertEqual(r.WINDOWS["late_three"], (1280, 1408, 1536))
        self.assertEqual(r.WINDOWS["nine"], tuple(range(512, 1537, 128)))
        points = {t: ((0, 0),) for t in r.POINTS}
        points[512], points[1024], points[1536] = (
            ((0, 2**60),),
            ((0, 1),),
            ((0, -(2**60)),),
        )
        values = r.readouts(points, ((3, 4),), 640)
        self.assertEqual(values["fixed"], points[640])
        self.assertEqual(values["final"], points[1536])
        self.assertEqual(values["weights"], ((3, 4),))
        self.assertEqual(values["three"][0][1], 1 / 3)
        self.assertEqual(values["nine"][0][1], 1 / 9)
        self.assertEqual(r.policy([[1, 0]], values["two"]), (1,))
        self.assertEqual(r.policy([[1, 0]], values["three"]), (0,))

    def test_shared_readouts_match_previous_archive(self):
        with lzma.open(r.HERE.parent / "single" / "a.jsonl.xz") as src:
            row = json.loads(src.readline())
        args = (row, "cliff", row["spec"]["seed"], row["model_seed"])
        old = single.check(*args)
        new = r.check(*args, {("cliff", k): 1536 for k in r.LOSSES})
        for loss in r.LOSSES:
            self.assertEqual(new[loss, "fixed"], new[loss, "final"])
            for key, previous in (
                ("weights", "weights"),
                ("nine", "teacher"),
                ("final", "final"),
            ):
                a, b = new[loss, key], old[loss, 128, previous]
                self.assertEqual(a["decisions"], b["rows"])
                for metric in (*r.METRICS, "changes"):
                    self.assertEqual(a[metric], b[metric])

    def test_nine_primary_intervals_and_panel_signs(self):
        groups, fixed = {}, {}
        for task, loss in product(r.TASKS, r.LOSSES):
            fixed[task, loss] = 512
            for key in ("fixed", "weights", "final", *r.WINDOWS):
                combined = []
                for p in ("a", "b"):
                    scores = {"weights": 2, "nine": 1, "three": 1.01 if p == "b" else 0}
                    rows = [
                        {
                            "mean": scores.get(key, 0),
                            "decisions": 4,
                            "changes": int(key != "nine"),
                        }
                    ] * 16
                    groups[p, task, loss, key] = rows
                    combined.extend(rows)
                groups["both", task, loss, key] = combined

        with redirect_stdout(io.StringIO()) as output:
            r.report(groups, fixed)
        rows = list(csv.DictReader(io.StringIO(output.getvalue()), delimiter="\t"))
        self.assertEqual(len(rows), 144)
        flags = [
            (row, ref)
            for row in rows
            for ref in ("fixed", "three")
            if row[f"vs_{ref}_primary"] == "1"
        ]
        self.assertEqual(len(flags), 9)
        for row, ref in flags:
            self.assertEqual((row["panel"], row["loss"]), ("both", "huber"))
            self.assertGreater(float(row[f"vs_{ref}_lower"]), 0)
            self.assertEqual(row[f"vs_{ref}_improves"], "1" if ref == "fixed" else "0")
            self.assertEqual(row["vs_fixed_wins"], "32")
            self.assertEqual(row["decisions"], "128")
            self.assertEqual(
                float(row["disagreement"]), 0 if row["readout"] == "nine" else 0.25
            )
        self.assertAlmostEqual(r.Z, 2.7729212946)
        self.assertEqual(
            r.difference([{"mean": 1e-10}, {"mean": -1e-10}], [{"mean": 0}] * 2)[2:],
            (0, 2, 0),
        )


if __name__ == "__main__":
    unittest.main()
