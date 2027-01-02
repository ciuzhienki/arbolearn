"""Fast checks for the measurement reader. No records, training, or compiler."""

import unittest

import audit
import report
from scope import BLOCKS, PANELS, schedule


def fixture(panel="a"):
    n = 48 if panel == "validation" else 96
    slots = n * 32
    lines = [f"MENU {n} {slots} {6 * n} {3 * n}"]
    for prefix in audit.service_order(15):
        mode = prefix[3]
        batch = int(prefix[4])
        rows = n if mode in ("Cache", "DirectCache") else 4 * n
        waves = ((n + batch - 1) // batch) * (rows // n)
        paid = (32 if mode in audit.DENSE else 7) * rows
        calls = [waves, rows, waves, paid]
        if mode in audit.DIRECT:
            calls = [0] * 4
        receipt = [7, paid, paid if mode == "Immediate" else waves, *calls]
        lines.append(" ".join([*prefix, *map(str, receipt), "a" * 16, "0.1"]))
    return [panel, 0, "boards", [1, 10, 15]], lines


class Reader(unittest.TestCase):
    def test_full_and_final_partial_batch(self):
        for panel, waves in zip(PANELS, (8, 12, 12), strict=True):
            result = audit.service(*fixture(panel))
            costs = result.costs
            self.assertEqual(costs["Shared32"].ns, 28)
            self.assertEqual(costs["Reuse32"].waves, waves)
            self.assertEqual(costs["Cache32"].initial, waves // 4)
            self.assertEqual(costs["Direct1"].initial, 0)
            self.assertEqual(costs["Immediate1"].waves, costs["Immediate1"].paid)
            self.assertEqual(costs["Cache1"].calls, result.full)

    def test_missing_or_reordered_measurement(self):
        job, lines = fixture()
        with self.assertRaises(ValueError):
            audit.service(job, lines[:-1])
        lines[2], lines[3] = lines[3], lines[2]
        with self.assertRaises(ValueError):
            audit.service(job, lines)

    def test_consistent_corruption_is_detected_by_work_and_coupling(self):
        job, lines = fixture()
        for col, wrong in (
            (6, "1"),
            (7, "3"),
            (9, "0"),
            (11, "18"),
            (12, "b" * 16),
            (13, "nan"),
        ):
            with self.subTest(column=col):
                fields = [row.split() for row in lines]
                for row in fields[1:]:
                    if row[3] == "Shared":
                        row[col] = wrong
                with self.assertRaises(ValueError):
                    audit.service(job, [" ".join(row) for row in fields])

    def test_index_schedule_checks_flags_and_streams(self):
        layout = audit.layout(23)
        rows = [" ".join(map(str, [*row, "1" * 16, *range(1, 9)])) for row in layout]
        jobs = [["a", 1, 23]]
        actual = audit.index(jobs, rows)
        self.assertEqual(set(actual.values()), {(16, 20)})
        self.assertEqual(len(actual), 7)
        for col in (4, 5, 6, 7):
            altered = rows.copy()
            row = altered[0].split()
            row[col] = "bad" if col == 6 else "0" if col == 7 else "-1"
            altered[0] = " ".join(row)
            with self.assertRaises(ValueError):
                audit.index(jobs, altered)

    def test_family_and_strict_boundary(self):
        self.assertLess(report.adjusted(20), 0.05)
        self.assertGreater(report.adjusted(19), 0.05)
        self.assertLess(2 * report.adjusted(21), 0.05)
        pairs = [(114, 100)] * 19 + [(115, 100)] * 4 + [(150, 100)]
        values = report.comparison("a", "boards", "Shared1", "Literal1", 115, pairs)
        self.assertEqual(values[5:8], [19, report.adjusted(19), 0])
        self.assertEqual(values[8:11], [1.14, 1.14, 1.15])
        self.assertEqual(values[-2:], [1.5, 23])

    def test_number_and_order_of_inputs(self):
        keys = {p: bytes([i]) * 32 for i, p in enumerate(PANELS)}
        indices, jobs = schedule(keys)
        self.assertEqual(len(indices), 2 * BLOCKS + 1)
        self.assertEqual(len(jobs), 2 * len(indices))
        self.assertTrue(all(job[-1][0] >> 24 == 0x76 for job in jobs))
        with self.assertRaises(ValueError):
            schedule(dict.fromkeys(PANELS, bytes(32)))


if __name__ == "__main__":
    unittest.main()
