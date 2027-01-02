"""Small counterexamples for optional native checks and data-free Python checks."""

import argparse
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

from review import maps, read
from tables import ALPHA, upper
from verify import WEIGHTS, Model, Reader, Record, check_collapse, choose, collapse


def sites(right):
    return bytes([0, 0, right] + [0] * 9 + [64]).hex()


def check_native(worker):
    # Two nonzero site rewards suffice to reproduce a reversal at the absolute noise floor.
    rows = []
    for n, mode in ((0, "raw"), (-20, "raw"), (-40, "raw"), (-40, "bound")):
        rows.append(f"example 0 {sites(48)} wet 2 8 std {n} {mode}\n")
    result = subprocess.run(
        [worker.resolve()],
        input="".join(rows),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    fields = [line.split() for line in result.stdout.splitlines()]
    if [int(row[8]) for row in fields] != [1, 1, 0, 1]:
        raise ValueError("expected a decision reversal only at tiny scale")
    if fields[0][8:] != fields[-1][8:]:
        raise ValueError("conversion into a common unit should preserve the control")
    print("Verified native unit conversion and the absolute floor")


class ControlTest(unittest.TestCase):
    def test_strong_prior_can_hide_the_better_step(self):
        game = Model(sites(28), "wet", 2)
        self.assertEqual(game.old[0], (405 / 2048, 191 / 2048))
        self.assertEqual(game.one(), (421 / 4096, 495 / 4096))
        scale, q = collapse(game, 0)
        self.assertEqual(q, game.one())
        self.assertEqual(choose(game, q, scale), 0)
        self.assertGreater(game.score[1] - game.score[0], 0.05)
        self.assertLess(scale * (q[1] - q[0]), math.log(3))
        self.assertEqual(collapse(game, None), (scale, q))

    def test_floor_and_rescaling(self):
        game = Model(sites(48), "wet", 2)
        scale, q = collapse(game, 1)
        self.assertEqual(choose(game, q, scale), 1)
        small = [math.ldexp(v, -40) for v in q]
        self.assertEqual(choose(game, small, 2 / 1e-8), 0)
        self.assertEqual(choose(game, small, math.ldexp(scale, 40)), 1)

    def test_constant_ring_and_full_reconstruction(self):
        game = Model("20" * 13, "wet", 1)
        self.assertEqual(game.score, (0.25, 0.25))
        self.assertEqual(game.one(), (7 / 32, 7 / 32))
        votes = tuple(collapse(game, w)[1] for w in WEIGHTS)
        scale, q = collapse(game, 1)
        record = Record(0, "331003100", scale, 0.75, game.one(), q, votes)
        self.assertEqual(Reader(game, record.trace).check(record, 8, "raw"), 4)
        check_collapse(game, record, "raw")
        with self.assertRaises(ValueError):
            Reader(game, record.trace[:-1]).check(record, 8, "raw")
        with self.assertRaises(ValueError):
            collapse(Model("20" * 13, "wet", 3), 1)

    def test_binomial_limits(self):
        self.assertAlmostEqual(upper(0, 128), 1 - ALPHA ** (1 / 128))
        self.assertEqual(upper(128, 128), 1.0)
        self.assertGreater(upper(1, 128), upper(0, 128))

    def test_no_archive_assumptions(self):
        self.assertEqual(len(maps()), 32)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            list(read(Path(tmp)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        check_native(args.worker)
    unittest.main(argv=["test_units"])
