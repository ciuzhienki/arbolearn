# usage: build.py --work DIR [--arm | --check]
"""Build the four-policy worker with the original scheduler."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, arm, check):
    work = work.resolve()
    target = work / "target"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0")
    for override in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"):
        env.pop(override, None)
    source = (HERE.parent / "floor/main.rs").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "00c7c9ff8347d9d6a89ab0f7b6591690c60d9c3309c9deb42a3f8e958849c765"
    ):
        raise ValueError("the registered scheduler changed")
    work.mkdir(parents=True, exist_ok=True)
    scheduler = work / "clock-scheduler.rs"
    scheduler.write_bytes(
        source[source.index(b"fn gains(") : source.index(b"fn assign(")]
    )
    env["CLOCK_SCHEDULER"] = str(scheduler)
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
        "clock",
        "-O",
        "-Dwarnings",
        "-L",
        f"dependency={libs}",
        str(HERE / "main.rs"),
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        flags += ["--extern", f"{name}={libs / f'lib{name}.rlib'}"]
    binary = work / "clock-run"
    if arm:
        binary = work / "clock-arm"
        linker = work / "clock-link"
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
        binary = work / "clock-tests"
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
