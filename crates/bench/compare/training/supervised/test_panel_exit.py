"""Run the CLI against simulated workers in both exit modes."""

import unittest
from itertools import count, product
from unittest.mock import patch

from test_panel import _audit, panel, simulate


class PanelExit(unittest.TestCase):
    def test_legacy_exit_preserves_reports_and_only_changes_long_failures(self):
        verify = panel.verify

        def check(records, *args, **kwargs):
            traces = records["rust"]["traces"]
            if traces.shape[1] in failures:
                traces[:, -1] += 1
            return verify(records, *args, **kwargs)

        for failures, audit in product(((), (33,), (129,), (33, 129)), (False, True)):
            with (
                self.subTest(failures=failures, audit=audit),
                patch.object(panel, "verify", check),
                patch.object(panel, "perf_counter_ns", side_effect=count()),
            ):
                report, code, _ = simulate(audit)
                old, status, _ = simulate(audit, legacy=True)
                self.assertEqual(code, int(bool(failures)))
                self.assertEqual(status, int(33 in failures))
                self.assertEqual(report, old)
                _audit.validate(old, status)
                _audit.validate(report, code, strict_exit=True)
                if status != code:
                    with self.assertRaisesRegex(ValueError, "wrong exit"):
                        _audit.validate(report, status, strict_exit=True)
                    with self.assertRaisesRegex(ValueError, "wrong exit"):
                        _audit.validate(old, code)

    def test_execution_error_takes_priority_in_both_modes(self):
        with patch.object(panel, "verify", side_effect=ValueError("invalid data")):
            for legacy in (False, True):
                report, code, _ = simulate(legacy=legacy)
                self.assertEqual(code, 2)
                self.assertEqual(report["timing"], "invalid")


if __name__ == "__main__":
    unittest.main()
