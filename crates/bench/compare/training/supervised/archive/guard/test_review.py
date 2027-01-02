"""Check the registered JAX comparison from the compressed records only."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard import review


class GuardPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = review.read()[0]

    def test_reference_build_inputs_and_schedule(self):
        layouts = review.columns.read(None, review.columns.HERE)[0]
        rust = review.rust
        prototype = rust.restore(review.lzma.decompress(rust.ARCHIVE.read_bytes()))[
            "guard"
        ]
        for change in (
            lambda r, t: r.update(powi=True),
            lambda r, t: r["execution"].update(program_sha256="0" * 64),
            lambda r, t: t.update(fixture="0" * 64),
            lambda r, t: t["build"].update(packed_columns=False),
            lambda r, t: t["jax"].update(precision="default"),
            lambda r, t: t["times_ns"]["rust"].pop(),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                reports = deepcopy(self.reports)
                report = reports["ce-odd-group"][0]
                change(report, report["trials"][0])
                with self.assertRaises(ValueError):
                    review.check(reports, layouts["columns8"], prototype)

    def test_failure_identifies_the_order_and_withholds_timings(self):
        reports = deepcopy(self.reports)
        report = reports["mse-wide-group"][0]
        t = report["trials"][0]
        t["checks"]["129"]["close"] = t["trajectory_match"] = False
        report["timing"] = "numerical_mismatch"
        del report["paired"], report["summary"]
        result = "\n".join(review.tables(reports))
        self.assertIn(f"mse-wide | 1 | {t['order'][0]} | 129", result)
        self.assertIn("mse-wide | guard | mismatch", result)
        self.assertNotIn("mse-wide | guard | P50", result)
        self.assertIn("ce-odd | guard | P50", result)


if __name__ == "__main__":
    unittest.main()
