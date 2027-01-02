"""Build the paired fixed-width worker from the locked local workspace."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, arm, check):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target = work / "target"
    args = ["--target", "aarch64-unknown-linux-gnu"] if arm else []
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0")
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--lib",
            "-j1",
            "-p",
            "arbolearn",
            "-p",
            "arbolearn-envs",
            *args,
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    libs = (target / args[1] if arm else target) / "release"
    flags = [
        "--edition=2024",
        "--crate-name",
        "priors",
        "-O",
        "-Dwarnings",
        "-L",
        f"dependency={libs}",
        *args,
        str(HERE / "main.rs"),
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        flags.extend(["--extern", f"{name}={libs / f'lib{name}.rlib'}"])
    binary = work / "priors"
    if arm:
        binary = work / "priors-arm"
        linker = work / "priors-link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        flags.extend(["-C", f"linker={linker}", "-C", "linker-flavor=gcc"])
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
    if check:
        binary = work / "priors-tests"
        flags.append("--test")
    subprocess.run(
        ["clippy-driver" if check else "rustc", *flags, "-o", binary],
        env=env,
        check=True,
    )
    if check:
        subprocess.run([binary, "--test-threads=1"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--arm", action="store_true")
    build(**vars(parser.parse_args()))
