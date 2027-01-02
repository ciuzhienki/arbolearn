"""Check branch choices offline. Optionally collect and audit four tiny synthetic panels."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE.parent / "budget")]

import policies as p
import run
from report import gain_gate
from test_budget import tie_pool


class Refit(unittest.TestCase):
    def test_threshold_equality_and_empty(self):
        x = tie_pool().tasks[0]
        view = x.views[2]
        view["Primitive"], view["Interrupt"], view["Suffix"] = 1, 2, 3
        self.assertEqual(p.evaluate(x, 2, 4, True), 3)
        self.assertEqual(p.evaluate(x, 2, 3, True), 1)
        self.assertEqual(p.evaluate(x, 2, 3, False), 2)
        x.counts[2] = (0, 0)
        self.assertEqual(p.evaluate(x, 2, 16, True), 1)
        self.assertEqual(p.evaluate(x, 2, 16, False), 2)

    def test_weights(self):
        x = tie_pool().tasks[0]
        self.assertAlmostEqual(p.weight(x, "triangle"), 0.008)
        self.assertEqual(p.weight(x._replace(band=3), "triangle"), 0)
        self.assertEqual(p.weight(x._replace(band=4), "outer"), 0)

    def test_selection_and_charges(self):
        pool = tie_pool()
        training = {(k, "main"): [pool] for k in p.SELECT}
        pick, _ = p.tune(training, 3)
        self.assertEqual(pick, dict.fromkeys(p.GRID, 1) | {"Length": 0})
        rows = list(p.variants(pool, pick))
        for k in rows[0][1]:
            charge = (
                12960 if k.endswith("96") else 23328 if k.endswith("192") else 18144
            )
            self.assertEqual(sum(c[k] for _, _, c in rows), charge)

    def test_slots(self):
        pool = tie_pool()
        for x in pool.tasks:
            x.views[:] = [r | {"Primitive": j} for j, r in enumerate(x.views)]
        rows = list(p.variants(pool, dict.fromkeys(p.GRID, 1)))
        self.assertEqual([y["Random"] for x, y, _ in rows], [1, 1, 1, 0, 0, 0])
        self.assertEqual([y["Uniform"] for x, y, _ in rows], [2] * 6)

    def test_gates(self):
        self.assertEqual(gain_gate(9, 1, 1, 1, 1, 1), (0, 1))
        self.assertEqual(gain_gate(10, 1, -1, 1, 1, 1), (0, 1))
        self.assertEqual(gain_gate(10, 1, 1, 1, 1, -1), (1, 0))

    def test_reject_missing(self):
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            run.archive(Path(folder))


def smoke(work):
    binary = run.bridge.build(work)
    panels = {k: (2, 0) for k in p.SELECT}
    seeds = {k: 31 + (i << 32) for i, k in enumerate((*p.SELECT, *run.BLIND))}
    run.bridge.collect(binary, work, seeds, panels)
    training, _, _ = run.replay(work, work, seeds, panels)
    pick, _ = p.tune(training, 3)
    panels = {k: (2, 2) for k in run.BLIND}
    config = p.settings(pick)
    run.bridge.collect(binary, work, seeds, panels, config)
    blind, _, _ = run.replay(work, work, seeds, panels, config)
    out = run.summarize(blind, pick, work)
    p.require(out["decision.tsv"].count("unresolved") == 2, "too little evidence")
    p.require(len(out["branches.tsv"].splitlines()) == 11, "missing branches")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        sys.argv.remove("--smoke")
        with TemporaryDirectory() as tmp:
            smoke(Path(tmp))
    unittest.main()
