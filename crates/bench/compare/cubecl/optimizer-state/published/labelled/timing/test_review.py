"""Exercise the publication gate with synthetic reports and no device access."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import review
import run


def worker(case, seed, mode):
    values = {k: [0] * n for k, n in review.sizes(case).items()}
    checks = [
        dict(step=n, clock=n if n != 1090 else None, quality=0.5, **values)
        for n in review.STEPS
    ]
    # The deliberately slow warmups and last sample must not determine P95.
    factor = 1 if mode == "once" else 2
    measured = list(range(1, 31)) + [7000]
    return {
        "case": case,
        "seed": seed,
        "mode": mode,
        "shape": review.CASES[case],
        "rate": 0.004,
        "setup_ns": 3000,
        "adoption_ns": 50,
        "publication_ns": [100] * 34,
        "times_ns": [x * factor * 10**6 for x in [8000] * 3 + measured],
        "peak_kib": 1024,
        "gpu_mib": None,
        "losses": [1] * 1090,
        "checks": checks,
    }


def raw(root, study=run.PUBLICATION):
    (root / "worker.sha256").write_text("f" * 64 + "  worker\n")
    (root / "protocol.sha256").write_bytes(
        (study.directory / "protocol.sha256").read_bytes()
    )
    (root / "versions.txt").write_text("NVIDIA A16\nrustc 1.100.1\n")
    (root / "orders.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in run.orders(study))
    )
    for job in run.orders(study):
        for mode in job["order"]:
            key = root / f"{job['case']}-{job['seed']}-{mode}"
            key.with_suffix(".json").write_bytes(
                review.line(worker(job["case"], job["seed"], mode))
            )
            key.with_suffix(".exit").write_text("0\n")


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            raw(Path(folder))
            cls.data, cls.versions = review.source(Path(folder))

    def test_window_panel_is_separate_and_has_its_own_numerator(self):
        original = list(run.orders())
        orders = list(run.orders(study=run.WINDOW))
        self.assertEqual({r["seed"] for r in orders}, set(range(8201, 8213)))
        self.assertTrue(all(set(r["order"]) == {"window", "once"} for r in orders))
        self.assertEqual(run.WINDOW.directory, review.HERE / "window")
        with tempfile.TemporaryDirectory() as folder:
            raw(Path(folder), study=run.WINDOW)
            data, versions = review.source(Path(folder), study=run.WINDOW)
            with self.assertRaises(ValueError):
                review.source(Path(folder))
        meta, *pairs = map(json.loads, data.splitlines())
        self.assertEqual(meta["protocol"], review.protocol(study=run.WINDOW))
        self.assertNotEqual(meta["protocol"], review.protocol())
        with self.assertRaises(ValueError):
            review.restore(data, versions)
        cases = review.restore(data, versions, study=run.WINDOW)
        lines = "\n".join(review.tables(cases, study=run.WINDOW))
        self.assertEqual(lines.count("2.0000 | 2.0000 | 0 / 0"), 3)

        first = pairs[0]
        first["losses"] = review.compare(
            [[1] * 1090, [2] * 1090], 1090, run.WINDOW.modes
        )
        amended = b"".join(map(review.line, [meta, *pairs]))
        cases = review.restore(amended, versions, study=run.WINDOW)
        lines = "\n".join(review.tables(cases, study=run.WINDOW))
        self.assertIn("First Index | Window | Once", lines)
        self.assertIn("1 | losses | 0 | 1.0 | 2.0", lines)
        self.assertEqual(lines.count("withheld"), 1)
        self.assertEqual(list(run.orders()), original)
        review.restore(self.data, self.versions)

    def test_per_seed_quantiles_exclude_warmup(self):
        cases = review.restore(self.data, self.versions)
        lines = "\n".join(review.tables(cases))
        self.assertEqual(lines.count("16.000 / 32.000 | 30.000 / 60.000"), 3)
        self.assertEqual(lines.count("0.5000 | 0.5000 | 12 / 12"), 3)
        self.assertIn("missing / missing", lines)

    def test_require_balanced_complete_schedule(self):
        orders = list(run.orders())
        for broken in (
            orders[1:],
            [orders[1], *orders[1:]],
            [row | {"order": list(review.MODES)} for row in orders],
        ):
            with self.assertRaises(ValueError):
                review.schedule(broken)

    def test_array_summary_preserves_signed_zero_and_first_difference(self):
        record = review.compare([[0, 1, 2], [-0.0, 1, 3]], 3)
        diff = review.witness(record, 3)
        self.assertEqual(diff, [0, 0, -0.0, 2, 1])
        self.assertLess(math.copysign(1, diff[2]), 0)
        record["difference"]["count"] = 0
        with self.assertRaises(ValueError):
            review.witness(record, 3)
        for invalid in ([math.inf], [1e60], [True], [], [0, 0]):
            with self.assertRaises(ValueError):
                review.compare([[0], invalid], 1)

    def test_failures_withhold_only_the_affected_case(self):
        meta, *pairs = map(json.loads, self.data.splitlines())
        pair = next(p for p in pairs if p["trial"]["case"] == "mse-wide")
        check = pair["checks"][2]
        check["clock"] = [1089, 1088]
        check["quality"] = [0.5, 0.5 + 1e-10]
        n = check["moments"]["length"]
        check["moments"] = review.compare([[0] * n, [1] + [0] * (n - 1)], n)
        pair["losses"] = review.compare([[0] * 1090, [0] * 1089 + [1]], 1090)
        data = b"".join(map(review.line, [meta, *pairs]))
        lines = "\n".join(review.tables(review.restore(data, self.versions)))
        self.assertEqual(lines.count("withheld"), 1)
        self.assertIn("mse-wide | withheld", lines)
        self.assertIn("1089 | quality", lines)
        self.assertIn("1089 | clock", lines)
        self.assertIn("1089 | moments", lines)
        self.assertIn("1090 | losses", lines)

    def test_invalid_process_evidence_is_rejected(self):
        _, pair, *_ = map(json.loads, self.data.splitlines())
        process = pair["once"]
        for invalid in (
            {"exit": 1},
            {"adoption_ns": 5000},
            {"peak_kib": 0},
            {"times_ns": [1] * 33},
            {"publication_ns": [10**12] * 34},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                review.check_run(process | invalid)
        with self.assertRaises(ValueError):
            review.restore(self.data, self.versions + b"changed\n")


if __name__ == "__main__":
    unittest.main()
