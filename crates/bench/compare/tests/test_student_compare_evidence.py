"""Check compact timing evidence with no accelerator or backend imports."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_student_compare import driver, fit, pair, quality

check = driver.check_student
FLAG = "--xla_gpu_deterministic_ops"


def measured(rust=0.0, jax=0.0):
    row = pair()
    reports = {}
    for name, weight in (("rust", rust), ("jax", jax)):
        fit_row = fit(driver.NAMES[name])
        fit_row["final"][0] = weight
        row["arms"][name]["f32_sha256"] = {
            key: check.f32_digest(fit_row[key]) for key in ("losses", "final")
        }
        reports[name] = fit_row
    return dict(
        row,
        program_sha256="b" * 64,
        deterministic_ops_requested=False,
        accuracy=check.compare(**reports),
        quality=quality(),
    )


class Evidence(unittest.TestCase):
    def test_record_explicit_request_only_and_reject_ambiguous_flags(self):
        requested = check.deterministic_ops_requested
        self.assertIs(requested({}), False)
        self.assertIs(requested({"XLA_FLAGS": FLAG + "=false"}), False)
        other = f'--xla_dump_to="/path {FLAG}=true ignored"'
        self.assertIs(requested({"XLA_FLAGS": other}), False)
        self.assertIs(requested({"XLA_FLAGS": other + f" {FLAG}=true"}), True)
        for bad in (
            "/private/file",
            FLAG,
            FLAG + "=1",
            FLAG + "=trueish",
            f"{FLAG}=true {FLAG}=false",
            f"{FLAG}=true {FLAG}=true",
        ):
            with self.subTest(flags=bad), self.assertRaises(ValueError):
                requested({"XLA_FLAGS": bad})

    def test_sign_bit_changes_without_numeric_or_policy_error(self):
        a, b = measured(), measured(-0.0)
        single = driver.summary([a])["repeatability"]["rust"]
        self.assertIsNone(single["last_fit_bitwise_equal"])
        report = driver.summary([a, b])
        rust = report["repeatability"]["rust"]
        self.assertEqual(rust["distinct_f32_sha256"], {"losses": 1, "final": 2})
        self.assertIs(rust["last_fit_bitwise_equal"], False)
        self.assertTrue(report["repeatability"]["jax"]["last_fit_bitwise_equal"])
        self.assertEqual(report["accuracy"]["final"]["max_abs"], 0)
        self.assertEqual(report["quality"]["jax"], report["quality"]["rust"])

    def test_repeatability_is_within_trainer_not_between_trainers(self):
        a, b = measured(jax=1.0), measured(jax=1.0)
        for row in (a, b):
            row["quality"]["arms"]["jax"].update(optimal=1, mean_regret=1.5)
            row["quality"]["pairs"][0].update(
                disagreements=3, equal_score_disagreements=1
            )
        b["arms"]["rust"]["repeat_loss_max_spread"] = 0.01
        report = driver.summary([a, b])
        for arm in report["repeatability"].values():
            self.assertIs(arm["last_fit_bitwise_equal"], True)
        rust = report["repeatability"]["rust"]
        self.assertEqual(rust["max_repeat_loss_spread"], 0.01)
        self.assertEqual(report["accuracy"]["final"]["max_abs"], 1)
        self.assertEqual(report["quality"]["jax"]["min_optimal"], 1)
        self.assertEqual(report["quality"]["jax"]["max_mean_regret"], 1.5)
        self.assertEqual(report["quality"]["max_unequal_score_disagreements"], 2)

    def test_missing_or_mixed_evidence_cannot_produce_a_fresh_summary(self):
        current = measured()
        old = current.copy()
        del old["program_sha256"], old["deterministic_ops_requested"]
        self.assertEqual(driver.summary([old]), driver.summary([pair()]))
        for invalid in [
            old,
            current | {"program_sha256": "c" * 64},
            current | {"deterministic_ops_requested": True},
            current | {"deterministic_ops_requested": 0},
        ]:
            with self.assertRaisesRegex(ValueError, "program"):
                driver.summary([current, invalid])
        bad = measured()
        arm = bad["arms"]["jax"]
        for field, altered in (("losses", "a" * 64), ("final", "g" * 64)):
            arm["f32_sha256"] = current["arms"]["jax"]["f32_sha256"] | {field: altered}
            with self.assertRaisesRegex(ValueError, "digest"):
                driver.summary([bad, current])


if __name__ == "__main__":
    unittest.main()
