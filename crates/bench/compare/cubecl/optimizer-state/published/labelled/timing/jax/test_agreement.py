"""Raw numerical gates and the shipped archive. No GPU or JAX required."""

import copy
import gzip
import json
import unittest

import agreement as audit


class Agreement(unittest.TestCase):
    def test_storage_order_is_by_shape_before_slot(self):
        dimensions = (1, 2, 4, 3)
        # W1, b2, b1, W2. Widening a layer must not swap the moments.
        packed = [
            v
            for i, n in ((1, 8), (4, 3), (2, 4), (3, 12))
            for j in (0, 10)
            for v in [i + j] * n
        ]
        expected = [1] * 8 + [2] * 4 + [3] * 12 + [4] * 3
        self.assertEqual(
            audit.align(packed, dimensions), expected + [10 + v for v in expected]
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            audit.align(packed, [3, 2, 3, 3])
        with self.assertRaisesRegex(ValueError, "length"):
            audit.align(packed[1:], dimensions)

    def test_witness_counts_include_near_zero_and_ignore_signed_zero(self):
        diff = audit.delta([1, -0.0, 4e-6, 6e-6, 2], [1.00001, 0.0, 0.0, 0.0, 1.0], 5)
        self.assertEqual((diff["first"][0], diff["failed"], diff["max_abs"]), (3, 2, 1))
        audit.validate(diff, 5)
        for edit in ({"first": [3, 0.0, 0.0]}, {"max_abs": 0}, {"failed": 0}):
            with self.assertRaises(ValueError):
                audit.validate(diff | edit, 5)
        for v in (float("nan"), float("inf"), 1e100):
            with self.assertRaises(ValueError):
                audit.delta([v], [0.0], 1)

    def test_later_agreement_cannot_clear_an_earlier_failure(self):
        checks, start = [], 0
        for step in audit.STEPS:
            row = {"step": step, "quality": [0.5, 0.5]}
            for field, n in {
                "losses": step - start,
                **audit.sizes("soft-tiny"),
            }.items():
                a = [0.0] * n
                b = a.copy()
                if step == 129 and field == "scores":
                    b[-1] = 1.0
                row[field] = audit.delta(a, b, n)
            checks.append(row)
            start = step
        audit.annotate("soft-tiny", checks)
        self.assertEqual([len(r["passed"]) for r in checks], [4, 3, 3, 3])

    def test_independent_schedules_and_archive(self):
        path = audit.STUDY.directory
        data = gzip.decompress((path / audit.review.ARCHIVE).read_bytes())
        versions = (path / "versions.txt").read_bytes()
        cases = audit.restore(data, versions)
        self.assertEqual([len(v) for v in cases.values()], [12] * 3)
        self.assertEqual(
            sum(len(q["checks"][-1]["passed"]) == 4 for v in cases.values() for q in v),
            16,
        )
        self.assertTrue(all(row[4:7] == ["-"] * 3 for row in audit.measurements(cases)))
        base = list(map(json.loads, data.splitlines()))
        for key, value in (
            ("checked_gradients", False),
            ("precision", "default"),
            ("powi", True),
        ):
            changed = copy.deepcopy(base)
            changed[0]["jax"][key] = value
            with self.assertRaisesRegex(ValueError, "settings"):
                audit.restore(b"".join(map(audit.line, changed)), versions)
        base[1]["jax"]["times_ns"] = base[1]["jax"]["times_ns"][1:]
        with self.assertRaises(ValueError):
            audit.restore(b"".join(map(audit.line, base)), versions)


if __name__ == "__main__":
    unittest.main()
