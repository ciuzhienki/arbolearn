"""Apply both menu revisions and run the original acceptance screen."""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPACT = HERE.parent / "compact"
sys.path.insert(0, str(COMPACT))
import study

build, c = study.build, study.c
TARGET = "crates/device/src/planner/decisions.rs"
FINAL = "38b0b24d6b1a3a01f377195c4f14278d57b16fa856ff41855d90b40733afaa03"
PATCH = c.ROOT / "crates/bench/measurements/scoped.patch"
INTERMEDIATE = build.AFTER
build.AFTER = "971e6b6da19b2bddfaf08447804d8f69330929d9d8f409a2a2bd2b6faf13213d"


def sources():
    # The reader accepts the original snapshot or the final implementation.
    for lock in (study.MENU / "source.sha256", COMPACT / "source.sha256"):
        for row in lock.read_text().splitlines():
            expected, name = row.split("  ")
            actual = build.digest(c.ROOT / name)
            if name == TARGET and actual == FINAL:
                continue
            c.require(actual == expected, f"changed input: {name}")
    files = [COMPACT / name for name in ("source.sha256", "cases.tsv")]
    files.extend(HERE / name for name in ("screen.py", "binaries.json", "protocol.md"))
    return c.w.listing(c.ROOT, [*files, PATCH])


def stage(folder):
    """Build control A from the original snapshot and patch a private copy for B."""
    c.require(build.IMAGE(c.ROOT) == build.BEFORE, "restore the original menu snapshot")
    source = folder / build.DEVICE
    shutil.copytree(c.ROOT / build.DEVICE, source)
    for patch, expected in ((study.PATCH, INTERMEDIATE), (PATCH, build.AFTER)):
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
            cwd=folder,
            input=patch.read_bytes(),
            check=True,
        )
        c.require(build.IMAGE(folder) == expected, "different device source")
    return source


# Select a new registration. The original input keys, checks, and decision remain fixed.
study.HERE = HERE
study.SOURCE = HERE / "source.sha256"
study.BINARY = HERE / "binaries.json"
study.LOCK = HERE / "records.sha256"
study.START = HERE / "started.json"
study.sources = c.sources = sources
build.stage = stage

if __name__ == "__main__":
    study.main()
