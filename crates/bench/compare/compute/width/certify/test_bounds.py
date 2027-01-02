"""Post hoc checks of opportunities with the two original cuts and solvers."""

import csv
import unittest
from pathlib import Path

from models import Stations


def screen():
    with Path(__file__).with_name("screen.tsv").open() as rows:
        return {
            (r["task"], r["rule"]): {
                key: int(val) for key, val in r.items() if val.lstrip("-").isdigit()
            }
            for r in csv.DictReader(rows, delimiter="\t")
        }


class TestBounds(unittest.TestCase):
    def test_fixed_order_cannot_be_the_only_obstacle(self):
        rows = screen()
        for task, deep, winner in (
            ("Jobs", 4, "Ordinary2"),
            ("Stations", 3, "Special"),
        ):
            shallow = rows[task, "Owner2"]
            alternative = rows[task, f"Rival{deep}"]
            self.assertGreater(shallow["floor"], alternative["calls"])
            self.assertEqual(shallow["floor"], rows[task, "Other2"]["floor"])
            # At the deeper cut even the initial scan with zero queries exceeds both controls.
            initial = rows[task, f"Predict{deep}"]
            for metric in ("candidates", "charged"):
                self.assertGreater(initial[metric], rows[task, winner][metric])

    def test_first_station_answer_has_a_fixed_base_cost(self):
        solver = Stations((0,) * 256, 0)
        solver.solve((2, 0, 0))
        # One position now, 32 in the next turn, and four entire layers after that.
        examined = 1 + 32 + 4 * 32**2
        bases = 32 + 5 * 32**2
        self.assertEqual(len(solver.cache), examined)
        self.assertEqual(solver.work.steps, bases)
        self.assertEqual(solver.work.keys, bases)
        self.assertGreaterEqual(solver.work.penalty, examined)

        rows = screen()
        setup = rows["Stations", "Predict2"]
        self.assertEqual(rows["Stations", "Owner2"]["no_calls"], 0)
        minimum = setup["candidates"] + setup["cases"] * (bases + examined)
        self.assertEqual(minimum, 181000)
        self.assertGreater(minimum, rows["Stations", "Special"]["candidates"])


if __name__ == "__main__":
    unittest.main()
