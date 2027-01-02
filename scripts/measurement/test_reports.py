"""Check published summaries with tiny synthetic observations and no historical data."""

import csv
import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from .catalog import MOVED, current
from .panels import budget_summary
from .publication import COLLECTED, TIMING, captured
from .rounded import column_sum, sequential_sum


class Publication(unittest.TestCase):
    def test_only_the_recorded_link_change_is_allowed(self):
        root = Path(__file__).resolve().parents[2]
        protocol = (root / current(TIMING) / "protocol.md").read_bytes()
        text = protocol if MOVED else captured(protocol)
        self.assertEqual(hashlib.sha256(text).hexdigest(), COLLECTED)
        old = text.replace(
            b"/burn/bench/supervised/fixture.rs",
            b"/crates/burn/bench/supervised/fixture.rs",
        )
        self.assertEqual(captured(old), text)
        for other in (text, old + b" ", old.replace(b"0.004", b"0.005")):
            with self.assertRaises(ValueError):
                captured(other)


class CliffCounts(unittest.TestCase):
    @staticmethod
    def write(path, events="8970000/3/1/4 8970000/4/1/7 8970001/3/2/9"):
        rows = ["panel,task,n,return,r_best_seed,posthoc_falls"]
        for panel in (8970, 8971):
            for task in ("Lake", "Cliff", "Contracts"):
                misses = ""
                if task == "Cliff":
                    misses = events if panel == 8970 else "8971000/3/1/4"
                rows.append(f"{panel},{task},256,0.4000,99999,{misses}")
        path.write_text("\n".join(rows) + "\n")

    def test_retain_aggregate_counts_and_precision(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "pooled.csv"
            self.write(path)
            summary = budget_summary(path)
            self.assertNotIn("8970000", summary)
            self.assertNotIn("99999", summary)
            fields = list(csv.DictReader(io.StringIO(summary)))
            self.assertEqual(len(fields), 6)
            self.assertEqual(fields[1]["return"], "0.4000")
            self.assertEqual(fields[0]["posthoc_missed_rows"], "")
            self.assertEqual(fields[1]["posthoc_missed_rows"], "3")
            self.assertEqual(fields[1]["posthoc_affected_fits"], "2")
            self.assertEqual(fields[1]["posthoc_falls_in_b"], "20")

    def test_reject_missing_or_repeated_observations(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "pooled.csv"
            for events in (
                "",
                "8970000/3/1/4 8970000/3/1/4",
                "8971001/3/1/1",
                "8970000/3/1/17",
            ):
                self.write(path, events)
                with self.subTest(events=events), self.assertRaises(ValueError):
                    budget_summary(path)
            self.write(path)
            lines = path.read_text().splitlines(keepends=True)
            for rows in (lines[:-1], lines + lines[1:2]):
                path.write_text("".join(rows))
                with self.assertRaises(ValueError):
                    budget_summary(path)


class Scoring(unittest.TestCase):
    def test_plain_sum_retains_exact_inputs_and_original_rounding(self):
        self.assertEqual(sequential_sum(iter([1e16, 1.0, -1e16])), 0.0)
        self.assertEqual(sequential_sum([2**60, 1, 2, True]), 2**60 + 4)
        self.assertEqual(sequential_sum([], start=Fraction(1, 3)), Fraction(1, 3))
        self.assertEqual(sequential_sum([Fraction(1, 3)] * 3), 1)

    def test_only_legacy_scoring_modules_use_plain_sum(self):
        runner = Path(__file__).resolve().with_name("rounded.py")
        with tempfile.TemporaryDirectory() as work:
            base = Path(work) / "bench/compare/compute/parallel"
            student = base / "gradients/student"
            boards = base / "boards"
            for folder, module, script in (
                (student, "simulate", "evaluate.py"),
                (boards, "metrics", "review.py"),
            ):
                folder.mkdir(parents=True)
                (folder / f"{module}.py").write_text("def score(x): return sum(x)\n")
                (folder / script).write_text(
                    f"from {module} import score\n"
                    "import sys\n"
                    "x = [1e16, 1.0, -1e16]\n"
                    "print(score(x), sum(x), *sys.argv[1:])\n"
                )
            (student / "data.py").write_text("")
            (student.parent / "recheck.py").write_text(
                "def run(name, *args): print('other', name, *args)\n"
                "def review(records, tmp, jobs):\n"
                "    run('student/evaluate.py', '--records', records)\n"
                "    run('report.py', jobs)\n"
            )
            for key in ("boards", "gradients"):
                result = subprocess.check_output(
                    [sys.executable, "-BS", runner, key, "--records", work],
                    cwd=work,
                    text=True,
                )
                self.assertIn(f"0.0 {sum([1e16, 1.0, -1e16])} --records {work}", result)
                if key == "gradients":
                    self.assertIn("other report.py 1", result)

    def test_aggregate_integer_counts_and_compensate_float_columns(self):
        counts = column_sum(iter([2**60, 1, 2, True]))
        self.assertIsInstance(counts, int)
        self.assertEqual(counts, 2**60 + 4)
        self.assertEqual(column_sum(iter([])), 0)
        self.assertEqual(column_sum(iter([1e16, 1.0, -1e16])), 1.0)

    def test_paired_search_keeps_integer_counts(self):
        runner = Path(__file__).resolve().with_name("rounded.py")
        with tempfile.TemporaryDirectory() as work:
            study = Path(work) / "bench/compare/compute/width/siblings"
            study.mkdir(parents=True)
            (study / "diagnose.py").write_text(
                "def aggregate(rows): return list(map(sum, zip(*rows)))\n"
            )
            (study / "review.py").write_text(
                "from diagnose import aggregate\n"
                "print(aggregate([(1, 1e16), (2, 1.0), (3, -1e16)]))\n"
            )
            answer = subprocess.check_output(
                [sys.executable, "-BS", runner, "siblings"], cwd=work, text=True
            )
        self.assertEqual(answer.strip(), "[6, 1.0]")

    def test_calibration_in_an_isolated_study(self):
        runner = Path(__file__).resolve().with_name("rounded.py")
        values = [1e16, 1.0, -1e16]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "bench/compare"
            scores = root / "training/quality/refresh/periods/review.py"
            scores.parent.mkdir(parents=True)
            scores.write_text("def score(x): return sum(x)\n")
            for name in ("support", "menu"):
                with self.subTest(study=name):
                    reader = root / "compute/stream" / name / "review.py"
                    reader.parent.mkdir(parents=True)
                    reader.write_text(
                        "import sys\n"
                        "sys.path.insert(0, 'bench/compare')\n"
                        "from training.quality.refresh.periods.review import score\n"
                        f"x = {values!r}\n"
                        "print(score(x), sum(x), *sys.argv[1:])\n"
                    )
                    output = subprocess.check_output(
                        [sys.executable, "-BS", runner, name, "--records", "two words"],
                        cwd=work,
                        text=True,
                    )
                    self.assertEqual(output, f"1.0 {sum(values)} --records two words\n")

    def test_correction_uses_the_same_sums_in_collection_and_review(self):
        runner = Path(__file__).resolve().with_name("rounded.py")
        with tempfile.TemporaryDirectory() as work:
            study = Path(work) / "bench/compare/compute/history/residual"
            study.mkdir(parents=True)
            (study / "correction.py").write_text(
                "def combine(blocks): return tuple(map(sum, zip(*blocks, strict=True)))\n"
            )
            # A change in accumulation order can break a tie in an empirical table.
            values = [1e16, 1.0, -1e16]
            for key, name in (("residual", "review.py"), ("residual-run", "run.py")):
                (study / name).write_text(
                    "import correction, sys\n"
                    f"x = {values!r}\n"
                    "print(correction.combine(zip(x, x)), sum(x), *sys.argv[1:])\n"
                )
                output = subprocess.check_output(
                    [sys.executable, "-BS", runner, key, "--records", "two words"],
                    cwd=work,
                    text=True,
                )
                self.assertEqual(
                    output, f"(1.0, 1.0) {sum(values)} --records two words\n"
                )

    def test_compensated_scoring_is_local_to_one_module(self):
        runner = Path(__file__).resolve().with_name("rounded.py")
        with tempfile.TemporaryDirectory() as work:
            study = Path(work) / "bench/compare/compute/history"
            study.mkdir(parents=True)
            (study / "oracle.py").write_text("def score(x): return sum(x)\n")
            reader = study / "review.py"
            reader.write_text(
                "import oracle, sys\n"
                "values = [1e16, 1., -1e16]\n"
                "print(oracle.score(values), sum(values), *sys.argv[1:])\n"
            )
            output = subprocess.check_output(
                [sys.executable, "-BS", runner, "history", "--records", "two words"],
                cwd=work,
                text=True,
            )
            original = sum([1e16, 1.0, -1e16])
            self.assertEqual(output, f"1.0 {original} --records two words\n")
