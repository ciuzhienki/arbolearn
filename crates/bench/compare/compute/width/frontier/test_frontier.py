"""Small synthetic controls for certification, readouts, and paired risk."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import report
import study
from audit import direct, draw
from record import Pick, parse
from report import budgets, clock, finite, harm, observed, upper, variance
from review import complete, source
from study import CONTROLS, plans


class TestFrontier(unittest.TestCase):
    def test_witness(self):
        # Two offers. Paying the second quote early moves the last query from A to B.
        def trial(front):
            active = [(price, 2, i) for i, price in enumerate((22, 18))]
            for _ in range(3):
                selected = max(
                    active, key=lambda x: (front and x[1] == 2, x[0] - 4 * x[1])
                )
                value, left, i = selected
                active.remove(selected)
                if left == 2:
                    active.extend(
                        (value - (7, 2)[i] - fee, 1, i) for fee in range(0, 8, 2)
                    )
                else:
                    active.append((value - 15, 0, i))
            return max((v - 6 * h, i) for v, h, i in active)[1]

        self.assertEqual((trial(False), trial(True)), (1, 0))

    def test_disjoint_harm_and_missing_changes(self):
        a = SimpleNamespace(action=0, loss=11)
        b = SimpleNamespace(action=1, loss=0)
        c = SimpleNamespace(action=2, loss=1)
        self.assertEqual(
            harm([(a, [b, c]), (a, [a, b]), (a, [a, a])], 20)[:3], [3, 2, 2]
        )
        self.assertEqual(harm([(a, [c])], 20)[:3], [1, 1, 0])
        self.assertFalse(harm([(a, [a])], 20)[-1])
        self.assertGreater(upper(0, 133), 0.05)
        self.assertLess(upper(0, 134), 0.05)
        self.assertEqual(upper(0, 0), 1)

    def test_tail_and_zero_variance(self):
        self.assertEqual(finite([-15, 3], 15), -15)
        self.assertLess(finite([0.005] * 2048, 15), 0)
        self.assertFalse(observed([1] * 128, 15)[-2])
        self.assertFalse(clock([1] * 128, 8)[-1])
        full = SimpleNamespace(ns=2000, rows=32, setup=50)
        self.assertEqual(budgets([(full, full)] * 2048, 32)[-2:], [True, False])
        short = SimpleNamespace(ns=2000, rows=15, setup=50)
        self.assertTrue(budgets([(short, short)] * 2048, 32)[-2])
        self.assertFalse(budgets([(short, short)] * 32, 32)[-2])
        self.assertLess(0.999**2048, 0.13)

    def test_bartlett(self):
        # The same variance follows from the squared window sums including endpoint padding.
        data = [0, 2, -4, 3, -1] * 8
        for lag in [8, 16]:
            padded = [0] * lag + data + [0] * lag
            n = lag + 1
            expected = (
                sum(sum(padded[i : i + n]) ** 2 for i in range(len(data) + lag)) / n
            )
            self.assertAlmostEqual(variance(data, lag), expected)

    def test_billing(self):
        row = "D 32 n4 0 1 3 32 32 0 256 32 256 0 100 5 7 200"
        a, b, *_ = parse(row, (32, "n4"), "route", 1, list(range(128)))
        self.assertEqual((a.ns, b.ns), (193, 195))
        for bad in [
            row.replace(" 1 3 ", " 2 3 "),
            row.replace("256 32", "255 32"),
            row[:-2],
        ]:
            with self.assertRaises(ValueError):
                parse(bad, (32, "n4"), "route", 1, list(range(128)))
        with tempfile.TemporaryDirectory() as path, self.assertRaises(ValueError):
            complete(Path(path))

    def test_labels_and_trial_order(self):
        case = draw("queue", 2048, 7)
        a, mask, paid, *_ = direct(case, 32, "d")
        self.assertTrue(mask & (1 << a))
        self.assertLessEqual(paid, 32)
        dev = plans("dev", ("queue", 2048, 0, 7), {})
        self.assertEqual(len(set(dev)), 182)
        self.assertIn((64, "l32"), dev)
        self.assertIn("Refill", CONTROLS["Admission"])

    def test_fixed_and_refill(self):
        route = draw("route", 8192, 2)
        self.assertEqual(direct(route, 64, "f2")[2:], (35, 10, 1145, 1))
        self.assertEqual(direct(route, 64, "rf2")[2:], (64, 14, 4126, 0))
        self.assertEqual(direct(route, 64, "re2")[2:], (64, 21, 3756, 0))
        self.assertEqual(direct(route, 64, "rf4")[0], 14)
        self.assertEqual(direct(route, 64, "re2")[0], 88)
        ranks = draw("route", 2048, 7)
        self.assertEqual(direct(ranks, 32, "m75")[1].bit_count(), 6)
        self.assertEqual(direct(ranks, 32, "g3")[1].bit_count(), 4)

    def test_manifest_and_salt_staging(self):
        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            fake = base / "manifest"
            fake.write_text("0  src/lib.rs\n")
            with self.assertRaises(ValueError):
                source(fake)
            panel = "dev"
            locked = {k: study.digest(k.encode()) for k in study.PANELS}
            (base / "commitments.json").write_text(json.dumps(locked))
            (base / "dev.txt").write_text(panel)
            with patch.object(study, "HERE", base):
                self.assertEqual(study.salts(base, (panel,)), {panel: panel})
                with self.assertRaises(FileNotFoundError):
                    study.salts(base, ("dev", "validation"))

    def test_claim_and_silent_failure(self):
        key = ("route", 2048, 32)
        selected = {(*key, k): v[0] for k, v in study.FAMILIES.items()}
        names = [
            *study.methods(*key, selected),
            "PlayOther",
            "NativeOther",
            "ReadOther",
        ]
        records = {}
        for p in study.BLIND:
            panel = {}
            for name in names:
                control = int(name != "Dynamic")
                panel[*key, name] = [
                    Pick(
                        i,
                        control,
                        control * (1000 + i),
                        0,
                        2,
                        32,
                        32,
                        0,
                        256,
                        20,
                        0,
                        500,
                        1100 + (1900 if control else i),
                    )
                    for i in range(160)
                ]
            records[p] = panel
        with (
            patch.object(report, "CASES", [key[:2]]),
            patch.object(report, "BUDGETS", [32]),
            patch.dict(study.PANELS, {p: 160 for p in study.BLIND}),
        ):

            def gates():
                rows = report.report(records, selected)["gates.tsv"].splitlines()[1:]
                return [r.split()[-1] for r in rows]

            self.assertEqual(gates(), ["1", "1"])
            for panel in records.values():
                panel[*key, "Refill"] = panel[*key, "Dynamic"]
            self.assertEqual(gates(), ["0", "1"])


if __name__ == "__main__":
    unittest.main()
