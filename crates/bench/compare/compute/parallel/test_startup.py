"""Verify the startup summaries with synthetic clocks and no study archives."""

import hashlib
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import startup


class Startup(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tables = Path(folder.name)

    def write(self, name, header, rows):
        file = self.tables / name
        file.write_bytes(startup.table(header, rows))
        return file

    def test_process_groups(self):
        modes = ("host", "queue", "capture", "eager")
        for study, count in (("resident", 8), ("affinity", 16)):
            with self.subTest(study=study):
                runs = [(f"part{i}", "9" if i < 8 else "9,10") for i in range(count)]
                self.write("runs.tsv", "process cpus", [("audit", "9"), *runs])
                if study == "resident":
                    self.write(
                        "setup.tsv",
                        "process n capture_ns eager_bytes inference_bytes predict_ns prepare_ns",
                        (
                            (name, n, i + 1, 100, 200, n, 7)
                            for i, (name, _) in enumerate([("audit", "9"), *runs])
                            for n in (1, 32)
                        ),
                    )
                requests = self.write(
                    "warm.tsv" if count == 8 else "first.tsv",
                    "process mode n budget ns",
                    (
                        (i if count == 8 else runs[i][0], mode, n, budget, i + 1)
                        for i, mode, n, budget in product(
                            range(count), modes, (1, 32), (32, 128)
                        )
                    ),
                )
                result = startup.summaries(study, self.tables)
                rows = result["startup.tsv"].splitlines()[1:]
                self.assertEqual(len(rows), 2 * count)
                self.assertEqual(rows[0], b"1\tcapture\t1\t32\t8\t1\t4.5\t4.500\t8")
                if study == "resident":
                    self.assertEqual(
                        result["plans.tsv"].splitlines()[1],
                        b"1\t9\t100\t200\t5\t9\t1\t1\t7\t7",
                    )
                    self.assertEqual(len(result["startup.sha256"].splitlines()), 2)
                else:
                    self.assertEqual(
                        rows[-1], b"2\tqueue\t32\t128\t8\t9\t12.5\t12.500\t16"
                    )
                with requests.open("ab") as out:
                    out.write(requests.read_bytes().splitlines()[1] + b"\n")
                with self.assertRaisesRegex(ValueError, "duplicate warm request"):
                    startup.summaries(study, self.tables)

    def test_tracking_panels(self):
        self.write("clocks.tsv", "arm w b n mode", [("aa", 4, 32, 1, "T16")])
        rows = [
            ("aa", f"{p}-4-32-1-T16", i, 2, 3, 4, 5, 6) for p, i in zip("ab", [1, 9])
        ]
        header = (
            "arm key pack_a_ns pack_b_ns setup_a_ns setup_b_ns labels_a_ns labels_b_ns"
        )
        self.write("startup.tsv", header, rows)
        result = startup.summaries("tracking", self.tables)
        self.assertEqual(
            result["preparation.tsv"].splitlines()[1:],
            [b"aa\t4\t32\t1\tT16\t2\t10\t4\t6\t8\t10\t12"],
        )
        self.write("startup.tsv", header, rows[:1])
        with self.assertRaisesRegex(ValueError, "incomplete startup panels"):
            startup.summaries("tracking", self.tables)

    def test_digest_and_table_set(self):
        cases = self.write("cases.tsv", "menu budget", [("sr", 2)])
        raw = self.write(
            "process.tsv",
            "menu budget panel order first_a_ns first_b_ns warm_a_ns warm_b_ns "
            "first_ratio warm_ratio sham_a sham_b",
            (
                ("sr", 2, p, order, 123, 123, 200, 100, 1, 0.5, 1, 1)
                for p, order in product("abcdefgh", ("ab", "ba"))
            ),
        )
        original = raw.read_bytes()
        for name in ("menus", "portable"):
            with self.subTest(study=name):
                study = self.tables / name
                study.mkdir()
                (study / cases.name).write_bytes(cases.read_bytes())
                result = startup.summaries(name, self.tables)
                self.assertEqual(
                    result["startup.sha256"],
                    hashlib.sha256(original).hexdigest().encode() + b"  process.tsv\n",
                )
                self.assertNotIn(b"first", result["timings.tsv"])
                self.assertTrue(
                    result["timings.tsv"].endswith(b"\t200\t100\t0.5\t1\t1\n")
                )
                for filename, data in result.items():
                    (study / filename).write_bytes(data)
                startup.compare(study, self.tables)
                raw.write_bytes(original.replace(b"123", b"124"))
                with self.assertRaisesRegex(ValueError, "startup.sha256"):
                    startup.compare(study, self.tables)
                raw.write_bytes(original)
                (study / cases.name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "cases.tsv"):
                    startup.compare(study, self.tables)
                (study / cases.name).unlink()
                with self.assertRaisesRegex(ValueError, "table set"):
                    startup.compare(study, self.tables)


if __name__ == "__main__":
    unittest.main()
