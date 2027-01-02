"""Check the original failures and reject inconsistent interventions offline."""

import json
import lzma
import unittest
from copy import deepcopy

import verify


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = lzma.decompress(verify.ARCHIVE.read_bytes())
        cls.pairs = verify.verify(cls.data)
        _, *cls.records = map(json.loads, cls.data.splitlines())
        cls.first = next(verify.cases())

    def test_all_inputs_and_both_power_settings(self):
        self.assertEqual(len(self.pairs), 24)
        native = self.pairs[::2]
        self.assertEqual(sum(not checks["129"]["close"] for checks, _, _ in native), 5)
        for checks, probe, full in self.pairs:
            self.assertEqual(bool(probe["changes"]), not checks["129"]["close"])
            self.assertTrue(all(full["close"].values()))
        for checks, _, _ in self.pairs[1::2]:
            self.assertTrue(all(c["close"] for c in checks.values()))
        with self.assertRaises(ValueError):
            verify.verify(self.data[: self.data.rstrip().rfind(b"\n")])

    def test_swapping_schedules_or_changing_rust_fails(self):
        integer = deepcopy(self.records[1])
        with self.assertRaisesRegex(ValueError, "wrong Adam"):
            verify.verify_trial(integer, self.first, False)
        integer["checks"]["33"]["rust"]["losses"][0] += 1
        with self.assertRaisesRegex(ValueError, "different Rust"):
            verify.verify_trial(integer, self.first, True)

    def test_first_edit_requires_the_original_coordinate(self):
        native = deepcopy(self.records[0])
        native["full"]["edits"][0][-1] ^= 1
        with self.assertRaisesRegex(ValueError, "different first edit"):
            verify.verify_trial(native, self.first, False)

    def test_unmodified_control_keeps_the_optimizer_state(self):
        integer = deepcopy(self.records[1])
        self.assertFalse(integer["full"]["edits"])
        integer["full"]["state_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "changed control state"):
            verify.verify_trial(integer, self.first, True)

    def test_joint_failure_survives_one_flip(self):
        checks, probe, full = next(
            row
            for row in self.pairs
            if row[1]["case"] == "joint-wide" and row[1]["seed"] == 1743102
        )
        self.assertFalse(checks["33"]["close"])
        self.assertEqual(probe["gate"]["step"], probe["first_param"])
        self.assertFalse(probe["perturbed"]["close"])
        self.assertEqual([e[0] for e in full["edits"]], [4, 69])
        self.assertTrue(all(full["close"].values()))


if __name__ == "__main__":
    unittest.main()
