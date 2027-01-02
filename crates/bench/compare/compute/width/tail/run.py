"""Replay the two Othello decisions with the project solver and search."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(work, check):
    work.mkdir(parents=True, exist_ok=True)
    target = work / "target"
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_PKG_RUST_VERSION="1.91",
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--lib",
            "-j1",
            "-p",
            "arbolearn",
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    binary = work / "replay"
    subprocess.run(
        [
            "clippy-driver" if check else "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            "--extern",
            f"arbolearn={target / 'release/libarbolearn.rlib'}",
            HERE / "replay.rs",
            "-o",
            binary,
        ],
        env=env,
        check=True,
    )
    subprocess.run([binary], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    run(options.work.resolve(), options.check)
