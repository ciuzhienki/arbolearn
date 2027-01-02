"""Stage a disposable source tree for the two gradient root builds. No Cargo calls."""

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workspace"))
from prepare import FEATURES, apply, copy_source, source_hashes
from study import ROOT


def stage(work):
    work.mkdir()
    copy_source(work)
    source_hashes(work, "baseline")
    for folder in (
        "device/bench",
        "bench/compare/training",
        "bench/compare/tests/q_control",
    ):
        for path in (ROOT / folder).rglob("*.py"):
            dest = work / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    apply(work, str(HERE / "roots"))
    (work / "features.txt").write_text(FEATURES + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="new source directory")
    stage(cli.parse_args().work.resolve())
