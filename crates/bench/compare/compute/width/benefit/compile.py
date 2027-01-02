# usage: compile.py --work DIR [--arm | --check]
"""Build the collector from the locked workspace with no new dependencies."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compile_worker(work, arm, check):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target = work / "target"
    flags = ["--target", "aarch64-unknown-linux-gnu"] if arm else []
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0")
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
    flags.extend(
        [
            "--edition=2024",
            "--crate-name",
            "benefit",
            "-O",
            "-Dwarnings",
            "-L",
            f"dependency={libs}",
            str(HERE / "src" / "main.rs"),
        ]
    )
    for name in ("arbolearn", "arbolearn_envs"):
        flags += ["--extern", f"{name}={libs / f'lib{name}.rlib'}"]
    binary = work / ("benefit-arm" if arm else "benefit-run")
    if arm:
        linker = work / "benefit-link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        flags += ["-C", f"linker={linker}", "-C", "linker-flavor=gcc"]
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
    if check:
        flags.append("--test")
        binary = work / "benefit-tests"
        subprocess.run(
            ["clippy-driver", *flags, "--emit", "metadata", "--out-dir", str(work)],
            env=env,
            check=True,
        )
    subprocess.run(["rustc", *flags, "-o", str(binary)], env=env, check=True)
    if check:
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--arm", action="store_true")
    modes.add_argument("--check", action="store_true")
    compile_worker(**vars(parser.parse_args()))
