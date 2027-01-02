"""Checks on tiny synthetic rows. No CUDA runtime or downloaded observations."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import ledger
import scores
from resolution import results
from resolution.run import DIR, keys, requests
from slate import ARMS, HEADER, HERE, Job, checks, panel, secrets, verify


def fixture(rows=61):
    job = Job("tiny", "check", 34, (rows, 4, 8, "f32", "one"), (0, 64))
    lines = ["\t".join(HEADER)]
    for task, count in (
        ("play", rows + 1),
        ("planes", 8 + 21 * rows),
        ("fresh", 4 + 6 * rows),
    ):
        for i, arm in enumerate(job.arms):
            grid = (rows + 63) // 64 if arm else (rows + 1) // 2
            fields = [
                "tiny",
                task,
                i,
                arm,
                12,
                1,
                rows,
                30,
                grid,
                64 if arm else 32,
                count,
                "57319d0c722147a1",
                0,
                8 * rows,
                4 * rows,
            ]
            lines.append("\t".join(map(str, fields)))
    return job, lines


class Review(unittest.TestCase):
    def test_read_invocations(self):
        job, lines = fixture()
        result = ledger.parse("\n".join(lines), [job])
        self.assertEqual(result["tiny"]["fresh"][0][0].grid, 31)
        for bad in [
            lines[:-1],
            lines + [lines[-1]],
            lines[:1] + lines[2:] + lines[1:2],
        ]:
            with self.assertRaises(ValueError):
                ledger.parse("\n".join(bad), [job])

    def test_reject_changed_output_or_geometry(self):
        job, lines = fixture()
        for column, value in enumerate(
            [
                "other",
                "after",
                "0",
                "63",
                "0",
                "2",
                "62",
                "8",
                "3",
                "32",
                "61",
                "57319d0c722147a0",
                "1",
                "0",
                "245",
            ]
        ):
            arm = lines[2].split("\t")
            self.assertNotEqual(arm[column], value)
            arm[column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                ledger.parse("\n".join([*lines[:2], "\t".join(arm), *lines[3:]]), [job])

    def test_registered_cases(self):
        keys = secrets(HERE / "reveal.txt")
        verify()
        for key in keys.values():
            jobs = list(panel(key, 2))
            self.assertEqual(len(jobs), 24)
            for job in jobs:
                self.assertEqual(job.arms, job.arms[::-1])
                self.assertCountEqual(job.arms[: len(ARMS)], ARMS)
        self.assertEqual(len(list(checks(keys["validation"]))), 80)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "keys"
            path.write_text(keys["validation"] + "\n")
            secrets(path, early=True)
            with self.assertRaises(ValueError):
                secrets(path)
            path.write_text("\n".join(reversed(list(keys.values()))))
            with self.assertRaises(ValueError):
                secrets(path)

    def test_no_extra_specialization(self):
        lines = [
            f"::scope{short}::{op}\tU32\t32\t{y}\t1\t{'b' * 64}"
            for short in ("::steps::search", "::search::labels", "::pass::update")
            for op, y in [("entry", 1), ("old", 2)]
        ]
        for i in range(1, len(lines), 2):
            *prefix, name, op = lines[i].split("::")
            lines[i] = "::".join([*prefix, "previous_" + name, op])
        self.assertEqual(len(ledger.trace_table("\n".join(lines))), 6)
        for bad in [lines[:-1], [*lines, lines[0]]]:
            with self.assertRaises(ValueError):
                ledger.trace_table("\n".join(bad))

    def test_split_launch_and_repeat_counts(self):
        streams = keys(DIR / "reveal.txt")
        self.assertEqual(list(streams), ["c", "d"])
        jobs = list(requests(streams["c"]))
        self.assertEqual(len(jobs), 864)
        self.assertEqual(sum(n * len(j.arms) for j, n in jobs), 86976)
        original = "1,61,30,1,64"
        candidate = "1,61,30,31,32"
        empty = "0,0,0,0,0"
        deep = Job("small", "fresh", 37, (61, 4, 8, "f64", "mixed"), (1, 32))
        self.assertEqual(
            results.validate_grid((original, candidate), deep, 1), (30, 370)
        )
        self.assertEqual(
            results.validate_grid((candidate, original), deep, 32), (30, 370)
        )
        shallow = deep._replace(shape=(61, 4, 8, "f64", "one"))
        self.assertEqual(
            results.validate_grid((original, empty), shallow, 1), (30, 370)
        )
        for job, arm in [(deep, 32), (shallow, 1)]:
            with self.assertRaises(ValueError):
                results.validate_grid((original, candidate), job, arm)
        header = "case task index arm tree read words checksum ns".replace(" ", "\t")
        line = (
            f"small\tfresh\t0\t1\t{original}\t{candidate}\t370\t57319d0c722147a1\t34,12"
        )
        next_line = f"small\tfresh\t1\t32\t{candidate}\t{original}\t370\t57319d0c722147a1\t35,44"
        text = f"{header}\n{line}\n{next_line}"
        data = results.parse(text, [(deep, 2)])
        self.assertEqual(data["small", "fresh"][1], {1: 46, 32: 79})
        for bad in ["35", "0,44", "-1,44", "3,5,4", "35,044", "35,44\nextra"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                results.parse(text.replace("35,44", bad), [(deep, 2)])

    def test_sign_bounds(self):
        self.assertGreater(70 * scores.tail(20), 0.05)
        self.assertLess(70 * scores.tail(21), 0.05)
        self.assertGreater(scores.tail(16), 0.05)
        self.assertLess(scores.tail(17), 0.05)
        self.assertLess(2 * scores.tail(18), 0.05)
        self.assertGreater(2 * scores.tail(17), 0.05)
        self.assertEqual(
            scores.adjust([Fraction(1, 10), Fraction(1, 100), Fraction(1, 9)]),
            [0.2, 0.03, 0.2],
        )
        with self.assertRaisesRegex(ValueError, "incomplete decisions"):
            scores.accepted([])


if __name__ == "__main__":
    unittest.main()
