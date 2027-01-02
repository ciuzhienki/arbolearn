"""Synthetic process reports. No timer, learner, or stored run is needed."""

import unittest
from copy import deepcopy

from panel import parse, result, settings


def fixture(case, **times):
    cfg = settings(case)
    counts = {
        "F": 336,
        "A": 336 // cfg["period"],
        "B": 336 // cfg["period"],
        "C": 0,
        "O": 0,
    }
    rows = ["test owner ... HEADS verified"]
    rows.extend(f"HEADS {m} 10 20 {times[m]} {counts[m]}" for m in cfg["order"])
    rows.append("test result: ok. 1 passed; 0 failed")
    return {
        "case": case,
        "config": cfg,
        "elapsed_ns": 10000,
        "cpu_ns": 9000,
        "data": parse("\n".join(rows)),
    }


class TestPanel(unittest.TestCase):
    def test_gate(self):
        for i in range(6):
            self.assertEqual(settings(i)["period"], 2 if i < 3 else 7)
            row = fixture(i, C=140, A=105, B=105, F=105, O=100)
            self.assertEqual(result(i, row)[1:], (True, True))
            row = fixture(i, C=140, A=104, B=105, F=105, O=100)
            self.assertEqual(result(i, row)[1:], (False, True))
            row = fixture(i, C=140, A=106, B=100, F=105, O=100)
            self.assertEqual(result(i, row)[1:], (False, False))
            row = fixture(i, C=90, A=110, B=110, F=110, O=100)
            self.assertEqual(result(i, row)[1:], (True, False))

    def test_records(self):
        with self.assertRaises(ValueError):
            parse("test result: ok. 1 passed; 0 failed")
        row = fixture(2, C=120, A=120, B=120, F=110, O=100)
        for slot, changed in ((-1, 1), (2, 110), (3, 10), (0, "F")):
            damaged = deepcopy(row)
            index = row["config"]["order"].index("O")
            damaged["data"][index][slot] = changed
            with self.assertRaises(ValueError):
                result(2, damaged)


if __name__ == "__main__":
    unittest.main()
