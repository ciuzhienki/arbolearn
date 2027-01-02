"""Check additional archive claims without a device or retained observations."""

import unittest

from evidence import BUILDS, verify


def inputs():
    yield {"kind": "start", "binaries": BUILDS}
    yield {"kind": "ready"}
    for label, size in [("stress", 1), ("new", 1), ("new", 32)]:
        for page in range(6):
            yield {
                "kind": "done",
                "cohort": label,
                "b": size,
                "page": page,
                "digests": {"full": "x", "newton": "y"},
            }


class Provenance(unittest.TestCase):
    def test_builds(self):
        for study in ("blocks", "bitwise"):
            verify(inputs(), study)
            records = list(inputs())
            records[0]["binaries"] = {**BUILDS, "host": "changed"}
            with self.assertRaises(ValueError):
                verify(iter(records), study)

    def test_claim(self):
        records = list(inputs())
        for bad in [records[:-1], records + records[-1:]]:
            with self.assertRaises(ValueError):
                verify(iter(bad), "bitwise")
        records[-1]["digests"]["full"] = "y"
        with self.assertRaises(ValueError):
            verify(iter(records), "bitwise")


if __name__ == "__main__":
    unittest.main()
