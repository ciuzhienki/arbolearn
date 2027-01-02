"""Post hoc lower envelopes of the published development counts."""

import csv
import unittest
from fractions import Fraction as F
from pathlib import Path


def curves(task, group, charge="calls"):
    with Path(__file__).with_name("screen.tsv").open() as source:
        rows = {}
        for row in csv.DictReader(source, delimiter="\t"):
            method = row["rule"]
            if row["task"] != task or row["changed"] != "0":
                continue
            if group != "matched" and (
                method.startswith("Predict") or method in {"Direct", "One"}
            ):
                continue
            if group in {"ordinary", "cuts"} and not method[-1].isdigit():
                continue
            if group == "ordinary" and not method.startswith(("Ordinary", "Rival")):
                continue
            rows[method] = (
                int(row["candidates"]),
                int(row["charged"]),
                int(row[charge]),
            )
        return rows


class Prices(unittest.TestCase):
    def check(self, rows, first, *switches):
        # At zero and every claimed crossing both adjacent winners must attain the minimum.
        # Linearity covers the intervals. The last winner also needs the least slope.
        for index in (0, 1):

            def best(price, index=index):
                costs = {k: v[index] + price * v[2] for k, v in rows.items()}
                return {k for k, cost in costs.items() if cost == min(costs.values())}

            active, previous = first, F(0)
            self.assertIn(first, best(previous))
            for name, *breaks in switches:
                price = F(breaks[index])
                self.assertGreater(price, previous)
                self.assertNotEqual(rows[active][2], rows[name][2])
                self.assertTrue({active, name} <= best(price))
                active, previous = name, price
            self.assertEqual(rows[active][2], min(row[2] for row in rows.values()))

    def test_extra_fee_per_cut_answer(self):
        self.check(curves("Jobs", "ordinary"), "Ordinary2", ("Rival4", 412, "35269/31"))
        self.check(
            curves("Stations", "ordinary"),
            "Rival2",
            ("Rival3", "224521/75", "478558/75"),
        )
        self.check(curves("Jobs", "cuts"), "Other2", ("Other4", "13154/31", "25059/31"))
        self.check(
            curves("Stations", "cuts"), "Other2", ("Other3", "223632/133", "25091/7")
        )
        for group in ("exact", "matched"):
            self.check(
                curves("Jobs", group), "Other2", ("Special", "7409/72", "2957/36")
            )
            self.check(curves("Stations", group), "Special")

    def test_extra_fee_per_recursive_lookup(self):
        self.check(
            curves("Jobs", "exact", "lookups"),
            "Other2",
            ("Other4", "26308/837", "16706/279"),
        )
        self.check(
            curves("Jobs", "matched", "lookups"),
            "Other2",
            ("Predict4", "12422/437", "47529/874"),
        )
        self.check(
            curves("Stations", "exact", "lookups"),
            "Special",
            ("Other2", "71716/14451", "83326/14451"),
            ("Other3", "223632/9125", "476729/9125"),
        )

    def test_count_the_keys_for_the_second_lower_bound(self):
        rows = curves("Stations", "matched")
        # The setup includes the prefix labels and initial scan. Each sorted base is another key.
        with Path(__file__).with_name("screen.tsv").open() as source:
            setup = next(
                row
                for row in csv.DictReader(source, delimiter="\t")
                if row["task"] == "Stations" and row["rule"] == "Predict2"
            )
        checked = int(setup["charged"]) + int(setup["cases"]) * (2 * 5152 + 4129)
        self.assertEqual(checked, 238856)
        self.assertGreater(checked, rows["Special"][1])


if __name__ == "__main__":
    unittest.main()
