"""Reconstruct both timed drivers from an isolated compute-spread source export."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = Path("bench/compare/compute/parallel")
WAVE = "65faebd9e5b2b1d1f5a64cbf799daf2a7287985f53dadc3fbd44aa4df0cce8f3"
POINT = "6f89bee92fcbf4412d9f70f6d393603a292f21053400fea618130bc6aefe2bca"


def apply(directory, patch):
    # Preserve the timed files including their trailing blank lines. The complete trees are hashed below.
    subprocess.run(
        ["git", "apply", "--whitespace=nowarn", str(HERE / patch)],
        cwd=directory,
        env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(directory.parent)),
        check=True,
    )


def stage(export, output):
    sys.path.insert(0, str(export / STUDY / "wavefront"))
    from cpu import signature
    from cpu import stage as base

    output.mkdir(parents=True)
    wave = output / "wave"
    src = base(wave)
    kernel = src / "kernel"
    reference = kernel / "reference"
    shutil.copytree(kernel / "revalue", reference / "revalue")
    shutil.copyfile(kernel / "revalue.rs", reference / "revalue.rs")
    text = (kernel / "expectation.rs").read_text()
    (reference / "expectation.rs").write_text(
        text.replace("revalue::layout::", "reference::revalue::layout::")
    )
    driver = wave / STUDY / "spread/driver"
    driver.mkdir(parents=True)
    shutil.copyfile(export / STUDY / "spread/driver/tasks.rs", driver / "tasks.rs")
    apply(wave, "wave.patch")
    folder = src / "bin/demo"
    folder.mkdir()
    (driver / "tasks.rs").rename(folder / "tasks.rs")
    shutil.copyfile(export / STUDY / "spread/driver/words.rs", folder / "words.rs")
    point = output / "point"
    shutil.copytree(wave, point)
    apply(point, "point.patch")
    for root, expected in ((wave, WAVE), (point, POINT)):
        paths = [f.relative_to(root) for f in root.rglob("*") if f.is_file()]
        if signature(root, paths) != expected:
            raise ValueError(f"source mismatch for {root}")
        print(root.name, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.export.resolve(), args.output.resolve())
