"""Build a deterministic play worker or the independent endgame verifier."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
ARCH = "aarch64-unknown-linux-gnu"


def shared(name, digest):
    data = (HERE.parent / "endgame" / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unregistered endgame source")
    return data


def oracle(work):
    source = shared(
        "oracle.rs", "025e097fed95e5769799f2a771ed8df37fa82392c837c6b846979c9e9e6afd49"
    )
    if source.count(b"(8..=10)") != 1:
        raise ValueError("missing root guard")
    program = work / "check11.rs"
    program.write_bytes(source.replace(b"(8..=10)", b"(11..=11)"))
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "-C",
            "strip=symbols",
            "-Dwarnings",
            program,
            "-o",
            work / "oracle",
        ],
        check=True,
    )


def build(work, arm, check):
    source = shared(
        "endgame.rs", "34c2aa6ca53115c06a392fe00dc947d670bd6f3a2bf525cbe678b9e4661435d0"
    )
    draw = work / "draw.rs"
    draw.write_bytes(
        source[
            source.index(b"fn draw(") : source.index(
                b"#[derive(Default)]\nstruct Leaves"
            )
        ]
    )
    target = work / "target"
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_PKG_RUST_VERSION="1.91",
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_ENCODED_RUSTFLAGS=remap,
        OTHELLO_DRAW=str(draw),
    )
    env.pop("RUSTFLAGS", None)
    args = ["--target", ARCH] if arm else []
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
            "-p",
            "arbolearn-envs",
            *args,
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    lib = (target / ARCH if arm else target) / "release/libarbolearn.rlib"
    args += [
        "--edition=2024",
        "--crate-name",
        "defaults",
        "-O",
        "-Dwarnings",
        "-C",
        "strip=symbols",
        remap,
        "--extern",
        f"arbolearn={lib}",
        HERE / "main.rs",
    ]
    binary = work / "defaults"
    if arm:
        binary = work / "defaults-arm"
        linker = work / "arm-link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
        args += ["-C", f"linker={linker}", "-C", "linker-flavor=gcc"]
    if check:
        for flags in ([], ["--test"]):
            subprocess.run(
                [
                    "clippy-driver",
                    *args,
                    *flags,
                    "--emit",
                    "metadata",
                    "--out-dir",
                    work,
                ],
                env=env,
                check=True,
            )
        args.append("--test")
        binary = work / "checks"
    subprocess.run(["rustc", *args, "-o", binary], env=env, check=True)
    if check:
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    for option in ("--arm", "--check", "--oracle"):
        mode.add_argument(option, action="store_true")
    options = parser.parse_args()
    folder = options.work.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    if options.oracle:
        oracle(folder)
    else:
        build(folder, options.arm, options.check)
