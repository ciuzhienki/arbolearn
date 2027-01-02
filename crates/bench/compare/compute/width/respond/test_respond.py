"""Exercise the screen on fixtures that are independent of all development jobs."""

import io
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import checks
import frames
import review


def row(index, law, net=0, changes=(), alarm=0):
    budget = 4057
    batches = [frames.Batch()]
    for j in range(1, 9):
        switch = int(j in changes)
        batches.append(frames.Batch(budget, 17, switch, switch, 100, 80))
    return frames.Row(
        index,
        law,
        7,
        20,
        0,
        alarm,
        4,
        (0, 1),
        Counter(roots=1, active=1, history=39, visits=32, calls=33),
        (3, 5, 7, 11, 13),
        tuple(batches),
        net,
        45000,
        1000,
    )


class Inputs(unittest.TestCase):
    def test_masses_and_marginalization(self):
        legal = [4, 7, 23]
        self.assertEqual(sum(checks.mass(legal, x) for x in range(64)), 2**64)
        self.assertEqual(checks.mass(legal, 4), checks.mass(legal, 7) + 1)
        odds = checks.forecast([[Fraction(2), Fraction(3)]] * 6)
        self.assertEqual(odds[2], Fraction(16, 9))

    def test_mixture_boundaries(self):
        self.assertEqual(checks.draw(checks.PRIOR, 2**63 - 1), 0)
        self.assertEqual(checks.draw(checks.PRIOR, 2**63), 1)
        self.assertEqual(checks.draw(checks.PRIOR, 2**64 - 1), 6)
        self.assertEqual(checks.draw([0, 1, 0], 2**64 - 1), 1)

    def test_independent_draws(self):
        all_rows = [job for p in frames.SIZES for job in frames.jobs(p)]
        self.assertEqual(len(all_rows), 2752)
        self.assertEqual(len({seed for job in all_rows for seed in job[2:]}), 6 * 2752)
        self.assertEqual({k[1] for k in frames.jobs("tune")}, set(range(7)))

    def test_search_counts_and_ties(self):
        prefix = "S 4 32 33 80 100 5 2 5:4:0.5 3:1:0.6 2:7:0.6\n"
        status, moves, charge = frames.read_search(io.StringIO(prefix), 44)
        self.assertEqual((status, moves, charge["calls"]), (4, (5, 2), 33))
        for bad in (prefix.replace("5 2 ", "5 3 "), prefix.replace("32 33", "32 34")):
            with self.assertRaises(ValueError):
                frames.read_search(io.StringIO(bad), 44)

    def test_altered_cost_and_coupling(self):
        line = "B 4057 17 2 1 300 0 1 0 40 81 0 0 0 0 0 0 0\n"
        audit = "A 40000 9999 1 0 40 0 0 0 0 0 0 0 1024 0\n"
        valid = line * 8 + audit
        groups, net, *_ = frames.read_result(io.StringIO(valid), 4057, 0, 0, 0, 0)
        self.assertEqual((groups[6].steps, net), (4057, -1024))
        for changed in (
            valid.replace(" 4057", " 4056", 1),
            valid.replace(" 17 2", " 17 3", 1),
            valid.replace(" 1024", " 1023"),
        ):
            with self.assertRaises(ValueError):
                frames.read_result(io.StringIO(changed), 4057, 0, 0, 0, 0)


class Screen(unittest.TestCase):
    def test_conditional_costs(self):
        trial = row(0, 0)
        for method in range(1, 9):
            cost = trial.cost(method)
            self.assertEqual(cost["steps"] + cost["history"], 4096)
            self.assertEqual(cost["calls"], 33)
        self.assertEqual(
            [trial.cost(j)["observe_ns"] for j in range(9)],
            [0, 0, 0, 0, 8, 14, 10, 0, 27],
        )
        self.assertEqual(trial._replace(alarm=9).cost(6)["observe_ns"], 21)
        self.assertEqual(trial.cost(0)["steps"], 0)

    def test_severity_and_sampling_error(self):
        trial = row(0, 0, -256, (5,))
        self.assertEqual(review.harm(trial, 5), (1, 0, 1))
        self.assertEqual(review.harm(trial, 6), (0, 0, 0))
        self.assertEqual(review.harm(trial._replace(net=-900), 5), (1, 1, 0))
        self.assertEqual(review.harm(trial._replace(net=200), 5), (0, 0, 0))

    def test_weights_and_ties(self):
        rows = [row(0, j) for j in range(7)]
        self.assertEqual(review.index_values(rows, lambda r: r.rule == 0, True), [0.5])
        with self.assertRaises(ValueError):
            review.index_values(rows[::-1], lambda r: r.net, True)
        self.assertEqual(review.select(rows)[0], 1)
        rows[0] = row(0, 0, 200, (2,))
        self.assertEqual(review.select(rows)[0], 2)

    def test_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for f in ("registration.json", "fit.txt", "tune.gz"):
                (path / f).write_bytes(b"fixture")
            review.lock(path, "prior", True)
            review.lock(path, "prior", False)
            with self.assertRaises(ValueError):
                review.lock(path, "changed", False)

    def test_precision_and_disagreements(self):
        self.assertEqual(review.conditional([0, 0], [0, 0]), ("-",) * 3)
        self.assertEqual(review.conditional([1, 0, 0], [1, 1, 0])[0], 0.5)
        gate = list(review.diagnostics("main", "half", [0.2, 0.2], [0, 0]))
        self.assertEqual(gate[0][-1], 0)
        self.assertEqual(
            len(list(review.diagnostics("reset", "uniform", [0.1, 0.2], [0, 1]))), 2
        )

    def test_inconclusive_results_stop(self):
        rows = [row(i, j) for i in range(2) for j in range(9)]
        with patch.dict(frames.SIZES, tune=2, probe=2):
            tables = review.tables({"tune": rows, "probe": rows}, 1)
        checks = tables["screen.tsv"].splitlines()[1:]
        self.assertEqual(len(checks), 10)
        self.assertEqual(sum(int(line.split()[-1]) for line in checks), 4)
        self.assertEqual(len(tables["quality.tsv"].splitlines()), 101)


if __name__ == "__main__":
    unittest.main()
