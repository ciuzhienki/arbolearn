# usage: build.py --work DIR [--arm | --check]
"""Compile the worker against the registered local Rust sources."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, arm, check):
    work = work.resolve()
    target = work / "target"
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_ENCODED_RUSTFLAGS=remap,
    )
    env.pop("RUSTFLAGS", None)
    # Use the exact paid readout and observation format from the frozen planner.
    setup = (HERE.parent / "ties/main.rs").read_bytes()
    if (
        hashlib.sha256(setup).hexdigest()
        != "b05aab4d72b78ee5e209c112f48ae15133adc2156767948a45b4aa97da9414e5"
    ):
        raise ValueError("changed planner")
    src = setup.decode()
    work.mkdir(parents=True, exist_ok=True)
    planner = work / "switch-planner.rs"
    planner.write_text(
        src[src.index("fn count(") : src.index("fn leaders(")]
        + src[src.index("struct Decision {") : src.index("fn order(")]
    )
    env["SWITCH_PLANNER"] = str(planner)
    arch = "aarch64-unknown-linux-gnu"
    flags = ["--target", arch] if arm else []
    packages = ["-p", "arbolearn", "-p", "arbolearn-envs"]
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--lib",
            "-j1",
            *packages,
            *flags,
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    libs = (target / arch if arm else target) / "release"
    flags += [
        "--edition=2024",
        remap,
        "--crate-name",
        "switch",
        "-O",
        "-Dwarnings",
        "-L",
        f"dependency={libs}",
        str(HERE / "main.rs"),
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        flags += ["--extern", f"{name}={libs / f'lib{name}.rlib'}"]
    binary = work / "switch-run"
    if arm:
        binary = work / "switch-arm"
        linker = work / "switch-link"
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
    if check:
        flags.append("--test")
        binary = work / "switch-tests"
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
