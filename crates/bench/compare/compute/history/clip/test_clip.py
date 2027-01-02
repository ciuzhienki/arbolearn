# usage: python3 -BS test_clip.py [--worker PATH]
"""Analytical edge cases and a synthetic public learner check."""

import argparse
import json
import subprocess
import unittest
from pathlib import Path

from check_clip import accounts, bits, count_error, mechanism, verify
from clip_tables import paired, report
from collect import ORACLE, activity, check, line, policy, preferred, selection

WORKER = None


class Contract(unittest.TestCase):
    def test_initial_reward_and_boundaries(self):
        enter, wait = bits(0.2), bits(0.1)
        no = [wait, enter]
        yes = [enter, wait]
        self.assertEqual(policy(yes * 32), (0.18,) * 16)
        self.assertAlmostEqual(policy(no * 16 + yes * 16)[-1], -0.04 + 0.95 * 0.08)
        self.assertLess(policy(no * 32)[9], 0.18)
        self.assertGreater(policy(no * 32)[10], 0.18)
        self.assertAlmostEqual(
            sum(policy(yes * 10 + no * 6 + yes * 3 + no * 13)) / 16, ORACLE
        )

    def test_development_tie(self):
        window = {"scores": [bits(0.0)] * 64}
        result = {
            "arms": [
                {"arm": a, "windows": [window, window]} for a in ("P7", "P14", "P28")
            ]
        }
        self.assertEqual(selection([result])["period"], 7)
        self.assertEqual(preferred([0.0, 5e-11, 1e-10]), 0)
        self.assertEqual(preferred([0.0, 2e-10, 0.0]), 1)
        b = [2**55 + i * 4096 for i in range(3)]
        with self.assertRaisesRegex(ValueError, "shared random counter"):
            check({"development": b, "screen": b})

    def test_no_screen(self):
        choice = {"period": 14, "gap": 0.0, "margin": 0.0002}
        t = report([], [], {}, choice, None, [], accounts())
        self.assertEqual(len(t["first.tsv"].splitlines()), 4)
        self.assertTrue(t["summary.tsv"].splitlines()[1].endswith("\t0\t0\t0"))

    def test_activation(self):
        def gate(changed):
            data = [{"arms": [{"arm": "C", "labels": [[[0, 1]] * n]}]} for n in changed]
            return activity(data, 14)["extend"]

        self.assertFalse(gate([100] * 7 + [0] * 9))
        self.assertFalse(gate([80] * 8 + [0] * 8))
        self.assertTrue(gate([90] * 8 + [0] * 8))

    def test_direction_and_safety(self):
        a = accounts()
        for name, ref in (("opt", 0.39 * 31 / 32), ("chosen", 0.08)):
            count_error(a[name], 0.5, 0.2, ref, ref > 0.2)
        self.assertEqual((a["opt"]["harm"], a["chosen"]["help"]), (1, 1))

        def passes(diffs):
            return paired("screen", 96, "C", "S", diffs, [0.0] * len(diffs), -0.0005)[
                -1
            ]

        self.assertTrue(passes([0.1] * 48))
        self.assertFalse(passes([-0.0005] * 48))
        self.assertFalse(passes([-0.02] * 2 + [0.1] * 46))
        self.assertFalse(passes([-0.001] * 24 + [0.1] * 24))

    def test_synthetic(self):
        if WORKER is None:
            self.skipTest("supply --worker for the public CPU checks")
        req = {"seeds": [11, 20, 38], "period": 14, "rotation": 0}
        out = json.loads(
            subprocess.check_output([WORKER, "--self-test"], input=line(req).encode())
        )
        verify(req, out, out.pop("cost"))
        self.assertEqual(mechanism(out, accounts())[0], 15)
        out["arms"][2]["limits"][13][3] ^= 1
        with self.assertRaisesRegex(ValueError, "publication"):
            mechanism(out, accounts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    WORKER = parser.parse_args().worker
    unittest.main(argv=["clip"])
