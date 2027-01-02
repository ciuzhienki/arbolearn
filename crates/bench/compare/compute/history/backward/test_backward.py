"""Small synthetic checks. No archive, compiler, or network is required."""

import tempfile
import unittest
from fractions import Fraction
from itertools import product
from math import fsum
from pathlib import Path
from types import SimpleNamespace

from audit import design, pool, predict, select
from report import gate, upper
from review import inventory
from world import AVAILABLE, METHODS, SCALE, TASKS, UNSEEN, Job, jobs, kernel, score


class Checks(unittest.TestCase):
    def test_holdout_and_nested_stream(self):
        self.assertEqual(UNSEEN, (2, 4, 7, 9))
        trial, raw = next(jobs("develop", bytes(32)))
        self.assertFalse(set(UNSEEN).intersection(trial.train + trial.test))
        self.assertEqual(len(raw), 2 + 768 * 2)
        self.assertEqual(set(raw[3 : 2 + len(trial.train) * 64 : 2]), {4})
        for task in TASKS:
            problem = Job(task, 0, (1, 2, 3), 0, AVAILABLE, UNSEEN)
            if task == "sale":
                self.assertEqual(score(problem, 1, bytes(192))[0], 0.5)
            self.assertEqual(
                score(problem, 0, bytes([1]) * 192)[0],
                0.5 if task == "maintenance" else 0.0,
            )

    def test_uniform_draws_match_integer_laws(self):
        for task, z, u, c, s, a in product(
            TASKS, range(2), (0, 63), (0, 11), range(4), range(2)
        ):
            job = Job(task, 0, (u,) * 3, z, AVAILABLE, UNSEEN)
            # Each group of first draws with the same extreme outcomes shares a conditional law.
            hist = {}
            for j in range(512):
                key = job.draw(c, s, a, j, 0), job.draw(c, s, a, j, 511)
                hist[key] = hist.get(key, (j, 0))[0], hist.get(key, (j, 0))[1] + 1
            mass = [0] * 5
            reward = 0
            for first, n in hist.values():
                for k in range(512):
                    r, status = job.draw(c, s, a, first, k)
                    mass[status] += n
                    reward += r * n
            amount, live = kernel(job, c, s, a, z)
            self.assertEqual(sum(mass), SCALE)
            self.assertEqual(amount, reward)
            self.assertEqual(dict(live), {j: n for j, n in enumerate(mass[:4]) if n})

    def test_tied_neighborhood_and_constant_shrinkage(self):
        self.assertEqual(
            tuple(AVAILABLE[k] for k in pool(AVAILABLE, "K2", 4)), (0, 5, 8)
        )
        for n, low, high in [(1, 0.934730, 1.006333), (4, 0.981817, 1.002658)]:
            constant = list(map(fsum, design(AVAILABLE, n)))
            self.assertAlmostEqual(min(constant), low, places=6)
            self.assertAlmostEqual(max(constant), high, places=6)

    def test_signed_masses_retain_source_context(self):
        counts = [(0.0, 1.0, 0.0, 0.0, 0.0, 0.0)] * 32
        future = [(float(i == 0), 0.0, 0.0, 0.0, 0.0) for i in range(12)]
        r = predict("R", AVAILABLE, 1, counts, future)
        m = predict("M", AVAILABLE, 1, counts, future)
        self.assertTrue(any(r[j] > 0 for j in range(4, 48)))
        self.assertEqual(max(m[4:]), 0.0)

    def test_controls_and_boundaries(self):
        values = (0.2, 0.3, 0.3 + 1e-11, 0.2, 0.2, 0.4)
        rows = {
            ("develop", task, n, m): [SimpleNamespace(test=v)]
            for task, n in product(TASKS, (1, 4))
            for m, v in zip(METHODS[1:], values, strict=True)
        }
        self.assertIn("1\tK2\tM", select(rows))
        self.assertEqual(gate(1, [0.005] * 64, [0.0] * 3), (True, True))
        self.assertEqual(gate(1, [0.005] * 64, [-0.01]), (False, True))
        self.assertFalse(gate(4, [0.02] * 63 + [-0.1], [])[1])
        self.assertFalse(gate(4, [0.02] * 60 + [-0.025] * 4, [])[1])
        self.assertAlmostEqual(upper(0, 64), 1 - float(Fraction(1, 80)) ** (1 / 64))

    def test_no_records(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            inventory(Path(folder))


if __name__ == "__main__":
    unittest.main()
