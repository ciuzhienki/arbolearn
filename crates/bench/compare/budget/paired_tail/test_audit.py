"""Check sample-level guarantees and retain negative cases against true scores."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit


def fit(**changes):
    key = 0xF171_0000_0000_0000 | (1 << 40) | (9730000 << 8)
    r = {field: 0 for field in audit.FIELDS}
    r.update(
        task="Lake",
        panel=9730,
        seed=9730000,
        key=key,
        trust=audit.TASKS["Lake"][3],
        draws=1408,
        slots=132,
        roots=11,
        rows8=88,
        rows128=1200,
        short="00000x0x000xx00x",
        long="10000x0x000xx00x",
        changes=1,
        j8=0.375,
        j128=0.25,
        calls=2560,
        shared=124,
        checks=8,
        enclosed=2000,
        backed=4000,
        low=-0.125,
        point=0.25,
        high=0.3,
        two=0.125,
        two_calls=240,
        two_shared=60,
        full=0.25,
        full_calls=2700,
        full_shared=160,
    )
    return SimpleNamespace(**(r | changes))


class TestTail(unittest.TestCase):
    def test_unresolved_and_false_promotion_are_different(self):
        unresolved = fit()
        settled = fit(low=0.125)
        for r in [unresolved, settled]:
            audit.check(r, {})
        self.assertFalse(audit.decisions(unresolved)["bounded"][0])
        self.assertTrue(audit.decisions(settled)["bounded"][0])
        out = {r["arm"]: r for r in audit.panel({}, [unresolved, settled])}
        self.assertEqual(out["bounded"]["losses"], 1)
        self.assertEqual(out["point"]["losses"], 2)
        self.assertEqual(
            out["point"]["validation_calls"], out["bounded"]["validation_calls"]
        )
        self.assertEqual(out["point"]["bounded_minus_arm"], 0.0625)

    def test_reject_invalid_limits_and_leakage(self):
        for x in (
            {"calls": 2558},
            {"calls": 2561},
            {"key": 9730000},
            {"full": -2.0},
            {"enclosed": 5000},
            {"checks": 0},
            {"changes": 0},
            {"two_calls": 2049},
            {"point": 0.25, "low": 0.1, "full": 0.0},
        ):
            with self.subTest(x=x), self.assertRaises(ValueError):
                audit.check(fit(**x), {})


if __name__ == "__main__":
    unittest.main()
