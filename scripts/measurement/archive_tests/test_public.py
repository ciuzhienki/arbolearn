"""Check public study membership without downloading any observations."""

import hashlib
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..catalog import MANIFEST, current, datasets

ROOT = Path(__file__).resolve().parents[3]
REVIEW = runpy.run_path(str(ROOT / current("bench/compare/published.py")))


class PublicStudies(unittest.TestCase):
    def test_catalog_and_independent_review_bind_the_same_records(self):
        groups = datasets((ROOT / MANIFEST).read_bytes())
        for key, expected in REVIEW["INPUTS"].items():
            with self.subTest(study=key):
                inventory = []
                for item in groups[key]["files"]:
                    name = Path(item["path"]).relative_to("bench/measurements")
                    self.assertEqual(name.parts[:2], ("records", key))
                    inventory.append((name.as_posix(), item["sha256"]))
                listing = "".join(
                    f"{value}  {name}\n" for name, value in sorted(inventory)
                )
                self.assertEqual(hashlib.sha256(listing.encode()).hexdigest(), expected)

    def test_reader_checks_paths_and_contents_before_replay(self):
        digest = hashlib.sha256(b"one").hexdigest()
        expected = hashlib.sha256(
            f"{digest}  records/study/value\n".encode()
        ).hexdigest()
        verify = REVIEW["verify"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(REVIEW["INPUTS"], study=expected),
        ):
            root = Path(tmp).resolve()
            item = root / "value"
            item.write_bytes(b"one")
            verify(root, "study")
            item.write_bytes(b"two")
            with self.assertRaisesRegex(ValueError, "changed public measurements"):
                verify(root, "study")
            item.write_bytes(b"one")
            item.rename(root / "renamed")
            with self.assertRaisesRegex(ValueError, "changed public measurements"):
                verify(root, "study")
            item.symlink_to(root / "renamed")
            with self.assertRaisesRegex(ValueError, "unexpected link"):
                verify(root, "study")
