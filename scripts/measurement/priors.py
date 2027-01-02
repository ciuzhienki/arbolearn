"""Review the mean-prior trial with its own two measured description strings."""

import subprocess
import sys
import tempfile
from pathlib import Path

from .catalog import digest, require
from .checkout import verify_inventory
from .snapshot import snapshot

STUDY = Path("bench/compare/compute/width/priors")


def review(root, copy):
    snapshot(root, copy, "priors")
    records = root / STUDY / "records"
    verify_inventory(records, root / STUDY / "records.sha256")
    for name in ("registration.json", "seeds.json", "selected.tsv", "frozen.json"):
        require(
            digest(root / STUDY / name) == digest(records / name), f"changed {name}"
        )
    result = copy / "out"
    subprocess.run(
        [
            sys.executable,
            "-BS",
            copy / STUDY / "review.py",
            "report",
            "--records",
            records,
            "--out",
            result,
        ],
        check=True,
    )
    for name in (
        "matrix.tsv",
        "paired.tsv",
        "settings.tsv",
        "costs.tsv",
        "summary.json",
    ):
        require(digest(result / name) == digest(root / STUDY / name), f"changed {name}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        review(Path.cwd(), Path(folder))
