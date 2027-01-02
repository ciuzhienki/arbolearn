"""Exercise cross-build checks on the archived A16 profiles only."""

import gzip
import json
import unittest

import compare


class GradientChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {
            arm: gzip.decompress((compare.HERE / f"{arm}.jsonl.gz").read_bytes())
            for arm in compare.ARMS
        }

    def change_profile(self, arm, edit):
        # Recompute the profile digest so the cross-build gate sees the change.
        head, first, *rest = self.data[arm].splitlines(keepends=True)
        meta, report = json.loads(head), json.loads(first)
        edit(report)
        first = json.dumps(report, separators=(",", ":")).encode() + b"\n"
        meta["runs"][0]["profile"] = compare.sha(first)
        changed = json.dumps(meta).encode() + b"\n" + first + b"".join(rest)
        return self.data | {arm: changed}

    def test_reusing_reference_in_both_positions(self):
        with self.assertRaisesRegex(ValueError, "different timing or tracing worker"):
            compare.audit(self.data | {"optimized": self.data["reference"]})

    def test_missing_guard_symbol_despite_identical_totals(self):
        def rename(report):
            kernels = report["captures"]["sequence"]["activity"]["kernel_breakdown"]
            symbol = next(k for k in kernels if k.startswith("guard_"))
            kernels["other_check"] = kernels.pop(symbol)

        with self.assertRaisesRegex(ValueError, "guard or Adam kernel count"):
            compare.audit(self.change_profile("reference", rename))

    def test_changed_gap_even_when_both_profiles_pass(self):
        def change(report):
            for row in report["checks"].values():
                row["gap"]["params"]["max_abs"] += 1e-8

        with self.assertRaisesRegex(
            ValueError, "different inputs, builds or numerical"
        ):
            compare.audit(self.change_profile("optimized", change))


if __name__ == "__main__":
    unittest.main()
