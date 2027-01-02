# usage: build.py --work DIR [--arm | --check]
"""Build the protected scheduler against the workspace libraries."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, arm, check):
    work = work.resolve()
    target = work / "target"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0")
    flags = ["--target", "aarch64-unknown-linux-gnu"] if arm else []
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--lib",
            "-j3",
            "-p",
            "arbolearn",
            "-p",
            "arbolearn-envs",
            *flags,
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    libs = (target / flags[1] if arm else target) / "release"
    flags += [
        "--edition=2024",
        "--crate-name",
        "floor",
        "-O",
        "-Dwarnings",
        "-L",
        f"dependency={libs}",
        str(HERE / "main.rs"),
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        flags += ["--extern", f"{name}={libs / f'lib{name}.rlib'}"]
    binary = work / "floor-run"
    if arm:
        binary = work / "floor-arm"
        linker = work / "floor-link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
        flags += ["-C", f"linker={linker}", "-C", "linker-flavor=gcc"]
    if check:
        flags += ["--test"]
        binary = work / "floor-tests"
    subprocess.run(
        ["clippy-driver" if check else "rustc", *flags, "-o", binary],
        env=env,
        check=True,
    )
    if check:
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--arm", action="store_true")
    modes.add_argument("--check", action="store_true")
    build(**vars(parser.parse_args()))
