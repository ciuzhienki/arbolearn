# usage: build.py --work DIR [--arm | --check]
"""Build the local Rust experiment with the locked workspace libraries."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(work: Path, arm: bool, check: bool) -> None:
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target = work / "target"
    args = ["--target", "aarch64-unknown-linux-gnu"] if arm else []
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_ENCODED_RUSTFLAGS=remap,
        CARGO_PKG_RUST_VERSION="1.91",
    )
    env.pop("RUSTFLAGS", None)
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--lib",
            "--locked",
            "--offline",
            "-j1",
            "-p",
            "arbolearn",
            *args,
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    libs = (target / "aarch64-unknown-linux-gnu" if arm else target) / "release"
    flags = [
        "--edition",
        "2024",
        "--crate-name",
        "frontier",
        remap,
        "-O",
        "-C",
        "strip=symbols",
        "-Dwarnings",
        "-L",
        f"dependency={libs}",
        *args,
        str(HERE / "main.rs"),
    ]
    flags += ["--extern", f"arbolearn={libs / 'libarbolearn.rlib'}"]
    if arm:
        linker = work / "link-arm"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
        flags += ["-C", f"linker={linker}", "-C", "linker-flavor=gcc"]
    binary = work / ("frontier-arm" if arm else "frontier-run")
    if check:
        subprocess.run(
            ["clippy-driver", *flags, "--emit", "metadata", "--out-dir", str(work)],
            env=env,
            check=True,
        )
        flags.append("--test")
        binary = work / "check"
        subprocess.run(
            ["clippy-driver", *flags, "--emit", "metadata", "--out-dir", str(work)],
            env=env,
            check=True,
        )
    subprocess.run(["rustc", *flags, "-o", str(binary)], env=env, check=True)
    if check:
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--arm", action="store_true")
    modes.add_argument("--check", action="store_true")
    options = parser.parse_args()
    build(options.work, options.arm, options.check)
