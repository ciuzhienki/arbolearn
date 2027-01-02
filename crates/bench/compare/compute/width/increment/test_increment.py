"""Exercise the reader, stopping rules, timing blocks, and simultaneous gates."""

import hashlib
import itertools
import math
import tempfile
import unittest
from pathlib import Path

import analysis
import review
import study
import verify as v
from policy import Proposal, optimize


class Rules(unittest.TestCase):
    def test_all_shapes_and_balanced_orders(self):
        self.assertEqual([len(v.shapes(b)) for b in v.BUDGETS], [5, 15])
        chosen = {"16": "11110000", "32": "44000000"}
        for b in v.BUDGETS:
            orders = [
                [m for k, m, _ in v.jobs("blind-a", i, chosen) if k == b]
                for i in range(8)
            ]
            self.assertTrue(
                all(set(col) == set(v.METHODS) for col in zip(*orders, strict=True))
            )
            self.assertEqual(
                56,
                len({(a, z) for row in orders for a, z in itertools.pairwise(row)}),
            )

    def test_one_extreme_minimum(self):
        # One perfect incumbent leaves no room for a strict improvement.
        no = v.Visible(4, 20, 20, (4,) * 8)
        other = v.Visible(4, 0, 1, (4,) * 8)
        rows = [other] + [no] * 7
        self.assertEqual(
            v.allocation(rows, 32, "gain", "-")[0], (4, 1, 1, 1, 1, 0, 0, 0)
        )
        self.assertEqual(
            v.allocation(rows, 32, "stop", "-")[0], (4, 0, 0, 0, 0, 0, 0, 0)
        )
        self.assertEqual(
            v.allocation(rows, 16, "fixed-stop", "22000000")[0],
            (2, 0, 0, 0, 0, 0, 0, 0),
        )
        self.assertEqual(v.allocation([no] * 8, 16, "stop", "-")[0], (0,) * 8)

    def test_incumbent_override_and_exact_value(self):
        row = v.initial.Menu(2, (4,) * 32, tuple(range(32)), 0)
        x = v.visible(row, (4, 5), 0)
        self.assertEqual((x.t, x.u), (8, 9))
        # Tying a rejected challenger cannot reclaim its previous proposal.
        self.assertEqual(v.extension(row, x, 0, (5, 5))[0], 0)
        self.assertEqual(v.extension(row, x, 0, (6, 5))[0], 2)
        self.assertEqual(v.visible(row, (4, 5), 1).t, 9)
        scores = v.priorities(*x)
        expected = 0
        den = math.comb(21, 16)
        for i in range(17):
            for j in range(17):
                top = 4 + max(i, j)
                if top > 9 and v.initial.risks()[2, 8, top] <= 500:
                    expected += (top - 8) * math.comb(i + 4, 4) * math.comb(j + 4, 4)
        self.assertEqual(scores[0], 1 + round(expected * 9_000_000 / (22 * den**2)))

    def test_joint_limit(self):
        self.assertEqual(optimize([Proposal(2, 300, True), Proposal(4, 300, True)]), 2)
        self.assertEqual(optimize([Proposal(4, 300, True), Proposal(4, 300, True)]), 1)
        self.assertEqual(optimize([Proposal(9, 501, True)]), 0)

    def test_no_unpaid_rows(self):
        item = v.initial.Menu(2, (4,) * 32, tuple(range(32)), 0)
        menus = (item,) * 8
        hits = ((16,) * 32,) * 8
        base = v.initial.settle(menus, (2,) * 8, [h[:2] for h in hits])
        rows = (v.visible(item, hits[0][:2], 0),) * 8
        task = (16, "keep", "-")
        field = "0,0,0,0,0,0,0,0,0,0,4,1,4,16,16"
        line = ["D", "16:keep:-", "0", "0", "4", "1", "1", "1", "0", "0", "0", "1"] + [
            field
        ] * 8

        def check(current):
            return v.controller(current, task, menus, hits, base, rows)

        self.assertEqual(check(line).actions, (0,) * 8)
        for change in [
            field + ",16",
            field[:-2] + "12",
            field.replace(",4,1,4", ",8,1,8"),
        ]:
            with self.assertRaises(ValueError):
                check([*line[:-1], change])
        with self.assertRaises(ValueError):
            check([*line[:4], "5", *line[5:]])


class Review(unittest.TestCase):
    def test_thresholds_and_clock(self):
        for n, k in ((4224, 168), (134, 0)):
            self.assertLess(analysis.upper(k, n), 0.05)
            self.assertGreater(analysis.upper(k + 1, n), 0.05)
        self.assertGreater(analysis.upper(0, 133), 0.05)
        self.assertEqual(analysis.upper(0, 0), 1.0)
        self.assertGreater(analysis.critical(132), analysis.Z)
        self.assertEqual(analysis.variance([1.0, 2.0, 3.0], 0), 3.0)

    def test_validation_uses_finalists_and_breaks_ties(self):
        self.assertEqual(
            study.rank({16: {"31000000": 2.0, "40000000": 1.0, "22000000": 2.0}}, True),
            {"16": ["22000000", "31000000"]},
        )
        self.assertEqual(
            study.rank({16: {"31000000": 2.0, "22000000": 2.0}}, False),
            {"16": "22000000"},
        )

    def test_resume_does_not_repeat_the_completed_blind_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "records"
            folder.mkdir()
            for name in study.FILES - {"blind-a.tsv.gz", "blind-b.tsv.gz"}:
                (folder / name).touch()
            self.assertEqual(study.outstanding(folder, False), v.BLIND)
            with self.assertRaises(ValueError):
                study.outstanding(folder, True)
            (root / "records.blind-a.partial-123").mkdir()
            self.assertEqual(study.outstanding(folder, True), v.BLIND)
            (folder / "blind-a.tsv.gz").touch()
            self.assertEqual(study.outstanding(folder, True), ("blind-b",))
            with self.assertRaises(ValueError):
                study.outstanding(folder, False)
            (folder / "blind-b.tsv.gz").touch()
            with self.assertRaises(ValueError):
                study.outstanding(folder, True)

    def test_missing_and_corrupt_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                list(v.read(folder / "missing", "dev", "debug", {}))
            manifest = folder / "sample.sha256"
            target = folder / "file"
            target.write_bytes(b"sample")
            manifest.write_text(hashlib.sha256(b"sample").hexdigest() + "  file\n")
            study.verify_manifest(manifest, folder, {"file"})
            target.write_bytes(b"other")
            with self.assertRaises(ValueError):
                study.verify_manifest(manifest, folder, {"file"})
            with self.assertRaises(ValueError):
                review.compare({"unexpected.tsv": ""}, folder)


if __name__ == "__main__":
    unittest.main()
