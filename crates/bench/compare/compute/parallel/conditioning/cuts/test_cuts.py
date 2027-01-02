"""Compare all three scalar paths with independent Python probability vectors."""

import math
import random
import subprocess
import sys
import unittest
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "gradients"))

# isort: split
from bounded.label import anchor
from orbits.windows import cyclic, paired


def packets():
    # Trailing priors are unpaid. No multiplier or score exists for them.
    yield [2, 3], 3, 7, [6], [-1.0], [[0], [0] * 7, [0], [0]]
    yield [5, 1, 8, 6], 3, 9, [3, 4, 9], [0.3, -1, 1], [[0, 1] * 75, [2], [2], [2]]
    top = 2**64 - 1
    for lo in (1, top - 1):
        prior = [top - 6, 2, 3, 1]
        rows = [[1, 2, 1], [0], [0], [0]]
        for q in ([-1, 1, -1], [1] * 3, [-1] * 3):
            yield prior, lo, top, [lo, lo, top], q, rows
    d = 65
    rows = [[*range(30)], [*range(30, 60)], [60, 61], [62, 63, 64, 64]]
    for m in ([3] * d, [3] * (d - 1) + [9]):
        yield list(range(1, 67)), 1, 9, m, [(i - 32) / 32 for i in range(d)], rows

    rng = random.Random(912409)
    for _ in range(128):
        d = rng.randint(1, 12)
        n = rng.randint(max(4, d), 24)
        tickets = list(range(d)) + rng.choices(range(d), k=n - d)
        rng.shuffle(tickets)
        cuts = [0, *sorted(rng.sample(range(1, n), 3)), n]
        rows = [tickets[a:b] for a, b in pairwise(cuts)]
        prior = [rng.randint(1, 10**10) for _ in range(d + rng.randrange(3))]
        lo = rng.randint(1, 100)
        hi = lo + rng.randint(1, 100)
        m = [rng.choice((lo, hi, rng.randint(lo, hi))) for _ in range(d)]
        q = [rng.choice((-1, 1, rng.uniform(-1, 1))) for _ in range(d)]
        yield prior, lo, hi, m, q, rows


def reference(prior, low, high, m, q, rows):
    d = len(m)
    data = [d, sum(prior), low, high, *prior[:d], *m, *q]
    for row in rows:
        data.extend((len(row), *row))
    values = []
    for method in (anchor, paired, cyclic):
        law = method(prior, low, high, rows, dict(enumerate(m)))
        mass = math.fsum(law.values())
        values.append(math.fsum(q[i] * w for i, w in law.items()) / mass)
    return " ".join(map(str, data)), values


class CutTests(unittest.TestCase):
    def test_scalar_matches_probability_vectors(self):
        stream, expected = zip(*(reference(*args) for args in packets()), strict=True)
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "-Dwarnings",
                    "-O",
                    HERE / "check.rs",
                    "-o",
                    exe,
                ],
                check=True,
            )
            output = subprocess.check_output([exe], input="\n".join(stream), text=True)
        for i, (row, want) in enumerate(
            zip(output.splitlines(), expected, strict=True)
        ):
            for j, (value, target) in enumerate(
                zip(map(float, row.split()), want, strict=True)
            ):
                with self.subTest(packet=i, method=j):
                    self.assertTrue(-1 <= value <= 1)
                    self.assertAlmostEqual(value, target, delta=2e-13)
                    if target in (-1, 1):
                        self.assertEqual(value, target)


if __name__ == "__main__":
    unittest.main()
