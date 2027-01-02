"""Check the anonymized replay order on a tiny, in-memory kernel trace."""

import json
import sqlite3
import unittest
from unittest.mock import patch

import verify


class Traversal(unittest.TestCase):
    def capture(self, order):
        db = sqlite3.connect(":memory:")
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                graphNodeId INTEGER, shortName INTEGER, start INTEGER, end INTEGER
            );
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES (1, 'refresh_kernel_test'), (2, 'other');
        """)
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?)",
            [(node, 2 if node else 1, i, i + 1) for i, node in enumerate(order, 400)],
        )
        activity = {
            "graph_nodes": {"kernel": {"distinct_ids": 2}},
            "kernels": verify.distribution([1] * 8),
            "kernel_breakdown": {"refresh_kernel_test": verify.distribution([1] * 4)},
        }
        with (
            patch.object(verify.sqlite3, "connect", return_value=db),
            patch.object(verify, "summarize_trace", return_value=activity),
        ):
            rows = verify.trace(verify.HERE, activity)
        return rows, activity

    def test_counts_follow_layout(self):
        self.assertEqual(verify.expected(8, False), [4] * 4)
        self.assertEqual(verify.expected(8, True), [2] * 4)
        self.assertEqual(verify.expected(32, False), [2])

    def test_no_timestamps_or_identifiers(self):
        rows, activity = self.capture([0, 0, 51, 52, 0, 0, 51, 52])
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[0]["refresh"], [["refresh_kernel_test", 1]] * 2)
        verify.traversal(json.loads(json.dumps(rows)), activity, [2, 2])
        self.assertEqual(rows, self.capture([0, 0, 1, 2, 0, 0, 1, 2])[0])

    def test_equal_totals_cannot_hide_different_order_or_repeated_node(self):
        for order in ([0, 0, 0, 1, 2, 0, 1, 2], [0, 0, 1, 2, 0, 0, 2, 2]):
            with self.subTest(order=order), self.assertRaises(ValueError):
                rows, activity = self.capture(order)
                verify.traversal(rows, activity, [2, 2])

    def test_edited_symbol_or_duration_is_rejected(self):
        for name, duration in (("refresh_kernel_other", 1), ("refresh_kernel_test", 2)):
            rows, activity = self.capture([0, 0, 1, 2, 0, 0, 1, 2])
            rows[0]["refresh"][0] = [name, duration]
            with self.assertRaises(ValueError):
                verify.traversal(rows, activity, [2, 2])


if __name__ == "__main__":
    unittest.main()
