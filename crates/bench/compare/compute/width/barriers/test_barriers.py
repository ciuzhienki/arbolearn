"""Offline examples with no seeds from the experiment."""

import json
import subprocess
import sys
import unittest
from itertools import product
from types import SimpleNamespace

import audit


class CutTests(unittest.TestCase):
    def test_integer_budgets(self):
        for k in range(1, 17):
            for n in (k, k + 1, 64, 256, 2**32 - 1):
                for mode in ("W", "M"):
                    profile = audit.counts(k, n, mode)
                    self.assertEqual(len(profile), k)
                    self.assertEqual(sum(profile), n)
                    self.assertTrue(all(v > 0 for v in profile))
                    self.assertEqual(profile, tuple(sorted(profile, reverse=True)))
                    if k >= 2:
                        self.assertLessEqual(profile[0] - profile[1], 1)
        self.assertEqual(audit.counts(4, 64, "M"), (21, 20, 13, 10))
        self.assertEqual(audit.counts(4, 64, "W"), (25, 24, 9, 6))
        with self.assertRaises(ValueError):
            audit.counts(4, 3, "W")

    def test_trace(self):
        result = SimpleNamespace(admitted=15, tried=15, visits=64, peak=25)
        control = SimpleNamespace(admitted=15)
        plays = {(1, 1, 64, "W4"): result, (1, 1, 64, "T4"): control}
        data = {"J": [SimpleNamespace(labels=range(12), plays=plays)]}
        self.assertEqual(
            list(audit.allocations(data)), [("J", "W4", 4, 64, 1, 25, "25,24,9,6")]
        )
        for name in ("peak", "tried", "visits"):
            before = getattr(result, name)
            setattr(result, name, before - 1)
            with self.assertRaises(ValueError):
                list(audit.allocations(data))
            setattr(result, name, before)
        control.admitted = 30
        with self.assertRaises(ValueError):
            list(audit.allocations(data))

    def test_uncertainty(self):
        parts = [SimpleNamespace(se=x) for x in (0, 0.03, 0.04)]
        self.assertAlmostEqual(audit.pooled_se(parts), 0.05 / 3)
        self.assertEqual(
            audit.rescale(
                [SimpleNamespace(unit=SimpleNamespace(task="G"), loss=lambda *args: 0)],
                "W16",
                SimpleNamespace(gain=0.5, se=0.1),
                10,
            ),
            ("W16", 0, 0.5, 0.1, "-"),
        )


def verify_profiles(program):
    """Check every count from complete synthetic searches against exact fractions."""
    remaining = set(product(range(2, 17), audit.design.BUDGETS, ("W", "M")))
    output = subprocess.check_output(
        [program, "--nocapture", "--exact", "checks::root_counts"], text=True
    )
    for line in output.splitlines():
        if line.startswith("root "):
            _, width, budget, mode, values = line.split(" ", 4)
            key = int(width), int(budget), mode
            remaining.remove(key)
            if tuple(json.loads(values)) != audit.counts(*key):
                raise ValueError(key)
    if remaining:
        raise ValueError("missing test profiles")
    print("Verified both complete visit profiles on 15 widths and two budgets.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--profiles":
        verify_profiles(sys.argv[2])
    else:
        unittest.main()
