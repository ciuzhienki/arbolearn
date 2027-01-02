# usage: build.py --work DIR [--arm | --check]
"""Build the single worker and reuse the original Othello generator and evaluator."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, arm, check):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = (HERE.parent / "endgame/endgame.rs").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "34c2aa6ca53115c06a392fe00dc947d670bd6f3a2bf525cbe678b9e4661435d0"
    ):
        raise ValueError("changed Othello control")
    shared = work / "othello.rs"
    shared.write_bytes(
        source[source.index(b"fn draw(") : source.index(b"struct Trial")]
    )
    target = work / "target"
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_PKG_RUST_VERSION="1.91",
        CARGO_TARGET_DIR=str(target),
        CARGO_ENCODED_RUSTFLAGS=remap,
        CARGO_INCREMENTAL="0",
        OTHELLO=str(shared),
    )
    env.pop("RUSTFLAGS", None)
    arch = "aarch64-unknown-linux-gnu"
    flags = ["--target", arch] if arm else []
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
            *flags,
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    library = (target / arch if arm else target) / "release/libarbolearn.rlib"
    flags += [
        "--edition=2024",
        "-O",
        "-Dwarnings",
        remap,
        "--extern",
        f"arbolearn={library}",
        HERE / "schedule.rs",
    ]
    binary = work / "schedule"
    if arm:
        linker = work / "schedule-link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
        flags += [
            "-C",
            f"linker={linker}",
            "-C",
            "linker-flavor=gcc",
            "-C",
            "strip=symbols",
        ]
        binary = work / "schedule-arm"
    if check:
        binary = work / "schedule-tests"
        flags.append("--test")
    subprocess.run(
        ["clippy-driver" if check else "rustc", *flags, "-o", binary],
        check=True,
        env=env,
    )
    if check:
        subprocess.run([binary, "--test-threads=1"], check=True)
        subprocess.run(
            [
                "clippy-driver",
                "--edition=2024",
                "-O",
                "-Dwarnings",
                HERE / "hex_check.rs",
                "--test",
                "-o",
                binary,
            ],
            check=True,
            env=env,
        )
        subprocess.run([binary, "--test-threads=1"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--arm", action="store_true")
    modes.add_argument("--check", action="store_true")
    build(**vars(parser.parse_args()))
