"""Offline checks for eligibility, frozen timing order, and numerical diagnostics."""

import csv
import math
import unittest
from array import array
from collections import Counter
from itertools import product

import study
from solver import DIRECT, FULL, HERE, SPARSE, H, M, Spec, counts, initial, verify


class Rules(unittest.TestCase):
    def test_panels(self):
        inputs = study.requests(bytes(32))
        self.assertEqual(len(set(study.order())), 18)
        self.assertEqual(set(inputs), set(study.order()))
        table = HERE.parent / "blocks/tables/exceptions.tsv"
        with table.open() as f:
            failures = tuple(
                tuple(int(r[key]) for key in ("index", "family", "inverse"))
                for r in csv.DictReader(f, delimiter="\t")
            )
        self.assertEqual(failures, study.MISSES)
        for b in (1, 32):
            settings = Counter(
                (f, k) for p in range(6) for f, _, k in inputs["new", p, b]
            )
            self.assertEqual(settings, dict.fromkeys(product(range(3), (4, 64)), b))
        for p in range(6):
            self.assertEqual(inputs["new", p, 32][:1], inputs["new", p, 1])
            self.assertEqual(inputs["stress", p, 1][0][0::2], study.MISSES[p][1:])
        self.assertEqual(
            len({x for p in range(6) for _, x, _ in inputs["new", p, 32]}), 192
        )
        with self.assertRaises(ValueError):
            study.requests(bytes(31))

    def test_order_and_domain(self):
        slots = {(i, s): j for i, j, s in study.schedules()}
        for spec in study.SPECS:
            self.assertEqual({slots[i, spec] for i in range(4)}, set(range(4)))
            if spec != FULL:
                self.assertEqual(
                    sum(slots[i, spec] < slots[i, FULL] for i in range(4)), 2
                )
        for spec in [DIRECT, SPARSE]:
            self.assertEqual(spec.shape(H, 32)[1:], (32, 256, 32768))
            for h, b in ((512, 1), (H, 2), (H, 0)):
                with self.assertRaises(ValueError):
                    spec.sizes(h, b)
        with self.assertRaises(ValueError):
            Spec("direct", 8, 5, 2).shape(H, 1)

    def test_signed_mismatch_and_prediction(self):
        data = array("d", [0.0]) * (3 * M)
        tail = array("d", [0.0, 0.0, 1.0])
        data[93] = -0.0
        self.assertEqual(initial(data, tail, 1, 0), [1, 94])
        data[M + 94] = -0.0
        self.assertEqual(initial(data, tail, 1, 0), [0, 0])
        data[M - 1] = -0.0
        with self.assertRaisesRegex(ValueError, "Newton terminal"):
            initial(data, tail, 1, 0)
        screen = study.Screen(H, 1, 0, [None, None], {})
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            screen.check("newton", array("d", [math.nan]))

    def test_progress(self):
        logs = [2, 1, -1, -1, 1, 1, 2, 9, 8, 8, 3, 0]
        self.assertEqual(counts(logs, "sparse")["serial"], 3)
        for k, v in [(1, 3), (3, 0), (5, 3), (6, 0), (8, 9), (9, 0), (11, 1)]:
            trial = list(logs)
            trial[k] = v
            with self.assertRaises(ValueError):
                counts(trial, "sparse")
        with self.assertRaises(ValueError):
            counts(logs, "direct")

    def test_common_contract(self):
        item = {"out": "a", "links": "c"}
        result = {
            "full": item,
            "newton": {"out": "b", "links": "e", "dirty": [[1, 251]]},
        }
        for key in ("sparse", "direct"):
            result[key] = item
            result[key + "_stats"] = {
                **item,
                "counts": [1, -1, -1, -1, 0, 0, 0, 251, 251, 251, 251, 0],
            }
        verify(result, 1, "a", "b")
        with self.assertRaisesRegex(ValueError, "prediction"):
            verify(result, 1, "a", "c")
        result["newton"]["dirty"] = [[1, 250]]
        with self.assertRaisesRegex(ValueError, "Newton boundary"):
            verify(result, 1, "a", "b")
        result["direct"] = {"out": "a", "links": "b"}
        with self.assertRaisesRegex(ValueError, "bit mismatch"):
            verify(result, 1, "a", "b")


if __name__ == "__main__":
    unittest.main()
