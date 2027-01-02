"""Check the worker exception on synthetic packets without training or records."""

import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import follow
from follow import HERE, d, recheck


def packet(folder, panel, worker):
    study = recheck.Review(folder, d.digest(HERE / "source.sha256"))
    study.output["selected.tsv"] = (HERE / "selected.tsv").read_text()
    plan = study.plan(panel, (), worker)
    data, cost, run = recheck.files(panel)
    (folder / data).write_bytes(gzip.compress(b""))
    (folder / cost).write_bytes(b"")
    info = dict(
        plan,
        n=len(plan["jobs"]),
        plan=hashlib.sha256(d.jsonline(plan).encode()).hexdigest(),
        data=d.digest(folder / data),
        cost=d.digest(folder / cost),
        elapsed=1,
        parent=0,
        children=1,
        rss_kib=1,
        workers=1,
    )
    del info["jobs"]
    (folder / run).write_text(d.jsonline(info))


class Follow(unittest.TestCase):
    @patch.object(d, "jobs", return_value=())
    def test_new_worker_still_checks_identity_and_observations(self, _jobs):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            packet(folder, "development", "1" * 64)
            packet(folder, "screen", "2" * 64)
            with self.assertRaisesRegex(ValueError, "historical worker"):
                follow.analyze(folder)
            with self.assertRaisesRegex(ValueError, "worker identity"):
                follow.analyze(folder, retrained=True)
            packet(folder, "screen", "1" * 64)
            with self.assertRaisesRegex(ValueError, "observations changed"):
                follow.analyze(folder, retrained=True)


if __name__ == "__main__":
    unittest.main()
