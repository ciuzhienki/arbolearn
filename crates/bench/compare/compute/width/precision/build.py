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
    # Compile unmodified helper functions from two measured sources.
    work.mkdir(parents=True, exist_ok=True)
    planner = work / "precision-planner.rs"

    def excerpt(name, sha, *spans):
        b = (HERE.parent / name).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(f"changed {name}")
        s = b.decode()
        return "\n".join(s[s.index(a) : s.index(z, s.index(a))] for a, z in spans)

    planner.write_text(
        excerpt(
            "src/tasks.rs",
            "4a8825c114332306bc43c49be5fbcc479e1f6702f8f63bb0f0bb517d1ab41b9b",
            ("fn contracts(", "fn inventory("),
            ("pub fn standardize(", "fn priors("),
        )
        + excerpt(
            "switch/main.rs",
            "ab3ea5d20a834652fa3254b3e0f072daaa9afb85d0a08e39435a17e491d2ff44",
            ("fn mass(", "fn table("),
            ("fn optimize(", "fn decide("),
        )
    )
    env["PRECISION_PLANNER"] = str(planner)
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
        "precision",
        "-O",
        "-Dwarnings",
        "-L",
        f"dependency={libs}",
        str(HERE / "main.rs"),
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        flags += ["--extern", f"{name}={libs / f'lib{name}.rlib'}"]
    binary = work / "precision-run"
    if arm:
        binary = work / "precision-arm"
        linker = work / "precision-link"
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
        binary = work / "precision-tests"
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
