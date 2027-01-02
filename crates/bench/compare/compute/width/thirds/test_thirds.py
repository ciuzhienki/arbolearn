"""Offline fixtures and table invariants. No measurements are needed."""

import csv
import unittest
from fractions import Fraction
from unittest.mock import patch

import collect as c
import effects
import influence
import integrity
import oracle
import review


def example():
    task = "spike"
    rng, draw, perm, _, order = c.streams("development", task, 0)
    unit, den, label, sample = oracle.environment(task, oracle.Events(rng))
    arms = oracle.Events(perm).permute(range(256))
    decisions = {}
    for b in oracle.Events(order).permute([64, 512]):
        data = []
        for j in range(b):
            slot = j % 4
            key = draw ^ (slot << 32) ^ (j // 4)
            x = sample(arms[slot], oracle.Events(key))
            data.append(f"{slot}:{x}".encode())
        decisions[b, "K4"] = 0, 1, 1, b" ".join(data)
    return [task, 0, unit, den, (2, 1, 1), list(map(label, arms)), decisions], {
        (task, b): [4] for b in (64, 512)
    }


class Checks(unittest.TestCase):
    def test_six_pulls(self):
        draws = [(0, 1), (1, 2), (2, 0), (1, 0), (1, 0), (3, 4)]
        self.assertEqual(oracle.flat("B3", 16, draws), 1)
        self.assertEqual(oracle.flat("B3", 16, [(i, 0) for i in (0, 1, 2, 0, 0, 3)]), 0)
        draws[4] = (3, 0)
        with self.assertRaises(ValueError):
            oracle.flat("B3", 16, draws)

    def test_halving(self):
        first = list(enumerate([1, 3, 4, 1, 2]))
        self.assertEqual(
            oracle.flat("ASH", 5, first + [(2, 0), (1, 2), (4, 1), (2, 0)]), 1
        )
        with self.assertRaises(ValueError):
            oracle.flat("ASH", 5, first + [(1, 2)])

    def test_bad_data(self):
        rec, caps = example()
        oracle.verify("development", rec, caps)
        rec[-2][2] = 7
        with self.assertRaises(ValueError):
            oracle.verify("development", rec, caps)
        for edit in ("outcome", "short", "missing"):
            rec, caps = example()
            k = (512, "K4")
            action, init, t, data = rec[-1].pop(k)
            if edit != "missing":
                wrong = data[:-1] + b"4" if edit == "outcome" else data[:-4]
                rec[-1][k] = (action, init, t, wrong)
            with self.assertRaises(ValueError):
                oracle.verify("development", rec, caps)

    def test_selection(self):
        scores = {("dispatch", 64, k): Fraction(9) for k in (4, 16, 32, 64)}
        values = {("dispatch", 64): [64, 16, 32, 4]}
        for panel, keep in (("development", [4, 16, 32]), ("validation", [4])):
            selected, _ = integrity.tune(panel, scores, values)
            self.assertEqual(selected[("dispatch", 64)], keep)
        self.assertEqual(c.grid("dispatch", 512), [4, 8, 16, 32, 64, 73, 128, 144])
        c.stream_check()
        with patch.dict(c.SEEDS, {"b": c.SEEDS["a"]}), self.assertRaises(ValueError):
            c.stream_check()

    def test_dependencies(self):
        for b, touched, slots, draws, last in [
            (64, 26, 21, 48, 49),
            (512, 140, 93, 327, 333),
        ]:
            support = influence.footprint(b)
            self.assertEqual(support.touched, touched)
            self.assertEqual(support.origin.slots, frozenset(range(slots)))
            self.assertEqual(len(support.origin.rows), draws)
            self.assertEqual(max(support.origin.rows), last)

    def test_bounds(self):
        self.assertAlmostEqual(effects.upper(0), 1 - (0.025 / 80) ** (1 / 128))
        self.assertLess(effects.upper(2), 0.1)
        self.assertGreater(effects.upper(3), 0.1)
        self.assertEqual(
            effects.harms([(1, 10), (-1, 10), (11, 100), (-2, 11)])[:2], (1, 1)
        )
        self.assertAlmostEqual(effects.screen([[-1, 1]] * 8)[1], 1 / (8**0.5))
        fixed = {
            (p, t, 64, "T16"): [(1, 50)] * 128 for p in ("a", "b") for t in c.WIDTHS
        }
        self.assertEqual(effects.verdict(fixed, 64, "T16", c.WIDTHS)[-1], "signal")
        self.assertAlmostEqual(review.original("dispatch", 1), 1.9 * 10 / 16)
        self.assertAlmostEqual(review.original("stock", 1), 1.9)

    def test_sources_and_tables(self):
        c.verify_sources()

        def read(name):
            with (c.HERE / name).open() as f:
                return list(csv.DictReader(f, delimiter="\t"))

        costs = read("costs.tsv")
        self.assertEqual(sum(int(row["decisions"]) for row in costs), 23360)
        quality = read("quality.tsv")
        self.assertEqual(len(quality), 72)
        for row in quality:
            self.assertAlmostEqual(
                float(row["regret"]), float(row["omitted"]) + float(row["within"])
            )
        for row in read("pairs.tsv"):
            self.assertEqual(sum(int(row[n]) for n in ("wins", "ties", "losses")), 256)
        self.assertEqual(len(read("screen.tsv")), 16)
        widths = read("widths.tsv")
        self.assertEqual(len(widths), 30)
        for row in widths:
            self.assertEqual(row["task"] == "all", int(row["n"]) == 1024)
        for row in read("reach.tsv"):
            self.assertEqual(row["touched"], "26" if row["budget"] == "64" else "140")

    def test_fresh_timing(self):
        payload = (c.HERE / "widths.tsv").read_bytes()
        changed = payload.rstrip().rsplit(b"\t", 1)[0] + b"\t1.00\n"
        item = {"widths.tsv": changed}
        review.compare(c.HERE, item, fresh=True)
        with self.assertRaises(ValueError):
            review.compare(c.HERE, item)
        item["widths.tsv"] = changed.replace(b"T16", b"T32")
        with self.assertRaises(ValueError):
            review.compare(c.HERE, item, fresh=True)


if __name__ == "__main__":
    unittest.main()
