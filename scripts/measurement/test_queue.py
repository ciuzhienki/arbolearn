"""Every compute study must run once even if it shares an older review's name."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from .catalog import MANIFEST

ROOT = Path(__file__).resolve().parents[2]


class ReviewQueue(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tree = Path(work.name).resolve()
        self.scripts = self.tree / "scripts/test"
        self.scripts.mkdir(parents=True)
        for entry in ("compute", "review"):
            shutil.copy2(ROOT / "scripts/test" / entry, self.scripts)
        self.env = dict(
            os.environ,
            ARBOLEARN_REVIEW_TREE=str(self.tree),
            ARBOLEARN_REVIEW_JOBS="2",
            PATH=f"{self.tree}{os.pathsep}{os.environ['PATH']}",
        )

    def review(self, *args):
        return subprocess.check_output(
            ["scripts/test/review", *args], cwd=self.tree, env=self.env, text=True
        ).splitlines()

    def stub(self, name, command):
        path = self.tree / name
        path.write_text("#!/bin/sh\n" + command + "\n")
        path.chmod(0o700)

    def test_all_registered_studies_are_queued_once(self):
        # Capture the work list before any reader opens its records.
        self.stub("xargs", "cat")
        entries = self.review("--full")
        catalog = ROOT / MANIFEST
        studies = [
            item["id"]
            for item in json.loads(catalog.read_bytes())["groups"]
            if item["id"].startswith("compute-")
        ]
        self.assertIn("compute-forward", studies)
        self.assertCountEqual(
            entries[:-1],
            ["earlier", "studies", "values", "strata", "forward", "parallel", *studies],
        )

    def test_outer_queue_owns_the_worker_budget(self):
        self.stub("xargs", 'cat >/dev/null && echo "$ARBOLEARN_REVIEW_JOBS $3 $4"')
        output = subprocess.check_output(
            ["scripts/test/compute"], cwd=self.tree, env=self.env, text=True
        )
        self.assertEqual(output.splitlines()[0], "1 -P 2")
        self.stub("scripts/test/compute", 'echo "$1 $ARBOLEARN_REVIEW_JOBS"')
        self.assertEqual(self.review("--part", "compute-gradients"), ["gradients 1"])

    def test_forward_dispatches_to_both_readers(self):
        self.stub("scripts/test/forward", 'echo "policy $#"')
        self.stub("scripts/test/compute", 'echo "study $# $1"')
        self.assertEqual(self.review("--part", "forward"), ["policy 0"])
        self.assertEqual(self.review("--part", "compute-forward"), ["study 1 forward"])


if __name__ == "__main__":
    unittest.main()
