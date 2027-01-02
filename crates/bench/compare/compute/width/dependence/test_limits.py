"""Check the registered source list and boundary cases without recordings."""

import unittest
from types import SimpleNamespace

import analysis as a
import reference as r


class Limits(unittest.TestCase):
    def test_registered_inputs(self):
        raw = (r.HERE / "source.sha256").read_bytes()
        self.assertEqual(
            r.digest(raw),
            "7bc33d892034eafaeaf5a3c62aa2cd2c72b980c53ea1920a73bb68487189c3b6",
        )
        present = {line.split("  ", 1)[1] for line in raw.decode().splitlines()}
        width = r.HERE.parent.relative_to(r.ROOT)
        needed = {
            "Cargo.toml",
            "Cargo.lock",
            "src/lib.rs",
            *(
                (width / x).as_posix()
                for x in (
                    "switch/policy.py",
                    "switch/main.rs",
                    "precision/main.rs",
                    "src/tasks.rs",
                    "oracle.py",
                    "plan.py",
                    "inference.py",
                    "measure.py",
                    "dependence/protocol.md",
                    "dependence/build.py",
                    "dependence/main.rs",
                    "dependence/analysis.py",
                    "dependence/reference.py",
                    "dependence/review.py",
                    "dependence/commitments.json",
                    "dependence/test_dependence.py",
                )
            ),
        }
        self.assertFalse(needed - present)

    def test_mask_lengths(self):
        self.assertEqual((2, 3, 8)[r.index(r.Stream(42), 3)], 8)
        for n in (2, 3, 8):
            for shared in (0, n // 2, n):
                mask = (1 << shared) - 1
                for value in range(1 << n):
                    self.assertEqual(
                        (value & (255 - mask)).bit_count(),
                        (value >> shared).bit_count(),
                    )
                left = r.fit([(1, 0)] * 32, n, shared, 21)
                right = r.fit([(1, mask)] * 32, n, shared, 21)
                self.assertEqual(left, right)

    def test_tied_selection(self):
        cell = r.CELLS[0]

        def panel(scores):
            arms = {
                name: SimpleNamespace(actions=(i,) * 8)
                for i, name in enumerate(r.FIXED)
            }
            return {
                cell: [SimpleNamespace(labels={"stable": (scores,) * 8}, arms=arms)]
            }

        panels = {"dev": panel((1, 1, 2)), "validation": panel((2, 3, 2))}
        # Fixed four would win validation but lost the development tie to fixed two.
        self.assertEqual(a.select(panels)[0][cell], "w2")
        panels["dev"] = panel((0, 1, 2))
        self.assertEqual(a.select(panels)[0][cell], "w4")

    def test_amortization_and_missing_changes(self):
        pool = SimpleNamespace(panel="blind-b", table_ns=(2112, 4224))
        self.assertEqual(
            [a.amortized(pool, x) for x in ("zero", "count", "gain")], [0, 1, 3]
        )
        self.assertFalse(a.risk_gate([False] * 1000, [False] * 500 + [True] * 500)[-1])
        self.assertTrue(a.risk_gate([False] * 1000, [True] * 1000)[-1])

    def test_retention(self):
        rows = (r.Menu(2, 2, (0,) * 32, tuple(range(32)), 0),) * 8
        labels = {name: (tuple(range(32)),) * 8 for name in r.LABELS}
        arms = {
            name: r.Decision((4,) * 8, (i,) * 8, (i,) * 8, r.policy.FULL, (1000,))
            for i, name in enumerate(r.METHODS)
        }
        pools = [
            r.Pool(panel, i, rows, labels, arms, 1000, (10, 20))
            for panel in r.BLIND
            for i in range(64)
        ]
        tables = {k: [] for k in a.HEADERS}
        a.outcomes(pools, ("overlap", 32), "w2", tables)
        retained = [row for row in tables["tests"] if row[3] == "retention"]
        self.assertEqual(len(retained), 2)
        for row in retained:
            self.assertAlmostEqual(row[5], -0.5)
            self.assertEqual(row[-1], 0)
        self.assertTrue(all(row[-1] == 0 for row in tables["summary"]))


if __name__ == "__main__":
    unittest.main()
