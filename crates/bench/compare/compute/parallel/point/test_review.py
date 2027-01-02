"""Small synthetic checks for the point-mass timing and identity gates."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from cross import limits
from deploy import batch, blocks
from jobs import COUNTS, SHAPES, TASKS, requests
from review import interval, read, risk
from visit_report import estimate


class Checks(unittest.TestCase):
    def test_seed_label_is_the_only_edit_to_the_repaired_collector(self):
        source = Path(__file__).with_name("deploy.py").read_bytes()
        self.assertEqual(source.count(b"SEED_SHA256"), 2)
        archived = source.replace(b"SEED_SHA256", b"KEY")
        self.assertEqual(
            hashlib.sha256(archived).hexdigest(),
            "948a77ce99b95eb7126259a333921a5531f6fe1f9813a51a7a839770905b00f0",
        )

    def test_separate_programs_cover_all_worlds_once_each(self):
        key = bytes(32)
        jobs = list(blocks(key, fresh=True))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(
            [arms for _, arms, _ in jobs], [("base", "direct"), ("direct", "base")] * 6
        )
        self.assertTrue(all(len(rows) == 4 * len(SHAPES) for _, _, rows in jobs))
        self.assertEqual(
            [line for _, _, rows in jobs for line in rows],
            list(requests(key, "a", fresh=True)),
        )
        self.assertEqual(estimate([(0.25, 0.5), (100.5, 50.25)]), 1)

    def test_first_tree_hash_must_match_steady_reads(self):
        line = "dev-00-tiny warm 0 31 8 1 f64 one 0,1,1,0"
        header = "case\ttask\tarm\tns\twords\thash\tretained\n"
        rows = [
            f"dev-00-tiny\t{task}\t{arm}\t10\t2\t000000000000000a\t0\n"
            for task in TASKS
            for arm in "0110"
        ]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "test.tsv").write_text(header + "".join(rows))
            err = folder / "test.err"
            first = "FIRST dev-00-tiny 7 11 000000000000000a\n"
            err.write_text(first)
            _, costs = batch(folder, "test", [line], True)
            self.assertEqual(costs["dev-00-tiny"]["start"], 18)
            for bad in ("", first * 2, first.replace("000a", "000b")):
                err.write_text(bad)
                with self.assertRaises(ValueError):
                    batch(folder, "test", [line], True)

    def test_fresh_orders_are_balanced_and_registered_keys_are_checked(self):
        key = bytes(32)
        runs = list(requests(key, "dev", fresh=True))
        self.assertEqual(len(runs), COUNTS["dev"] * len(SHAPES))
        self.assertEqual(runs, list(requests(key, "dev", fresh=True)))
        self.assertEqual(len({x.split()[2] for x in runs}), len(runs))
        self.assertEqual({x.split()[-1] for x in runs}, {"0,1,1,0", "1,0,0,1"})
        with self.assertRaisesRegex(ValueError, "unregistered"):
            list(requests(key, "dev"))

    def test_only_the_cuda_depth_one_plan_has_no_real_tree(self):
        line = "dev-00-tiny warm 0 31 8 1 f64 one 0,1,1,0"
        header = "case\ttask\tarm\tns\twords\thash\tretained\n"
        rows = [
            f"dev-00-tiny\t{task}\t{arm}\t10\t2\t000000000000000a\t0\n"
            for task in TASKS
            for arm in "0110"
        ]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "times.tsv"
            path.write_text(header + "".join(rows))
            _, samples = read(path, [line], cuda=True)
            self.assertEqual(samples["dev-00-tiny", "value"], (20, 20))
            for job, cuda in ((line, False), (line.replace(" one ", " mixed "), True)):
                with self.assertRaisesRegex(ValueError, "invalid measurements"):
                    read(path, [job], cuda=cuda)
            for change in (rows[:-1], rows + rows[:1], rows[1:] + rows[:1]):
                path.write_text(header + "".join(change))
                with self.assertRaises(ValueError):
                    read(path, [line], cuda=True)
            rows[1] = rows[1].replace("000a", "000b")
            path.write_text(header + "".join(rows))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                read(path, [line], cuda=True)

    def test_paired_order_statistics_and_material_harm(self):
        self.assertEqual(interval(range(1, 49)), (14, 35))
        self.assertEqual(limits(range(1, 49), 1), (14, 24.5, 35))
        cells = {
            ("a", "value"): [(1.11, 4.99)],
            ("a", "rank"): [(1.10, 100)],
            ("b", "value"): [(1.11, 5.01)],
        }
        self.assertEqual(risk(cells)[:3], ({("b", "value")}, 1, 3))


if __name__ == "__main__":
    unittest.main()
