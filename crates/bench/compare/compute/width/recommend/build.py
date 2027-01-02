"""Build a single worker from the registered driver fragments."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
ARM = "aarch64-unknown-linux-gnu"


def extract(work, env, name, rel, first, last):
    text = (HERE.parent / rel).read_text()
    if text.count(first) != 1 or text.count(last) != 1:
        raise ValueError("ambiguous shared code boundary")
    path = work / f"{name}.rs"
    path.write_text(text[text.index(first) : text.index(last, text.index(first))])
    registry = HERE / "tools.tsv"
    if registry.exists():
        expected = dict(line.split() for line in registry.read_text().splitlines()[1:])
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
            raise ValueError("modified driver fragment")
    env[name] = str(path)


def build(work, root, libs, arm, check):
    env = dict(os.environ, CARGO_PKG_RUST_VERSION="1.91", CARGO_INCREMENTAL="0")
    work.mkdir(exist_ok=True, parents=True)
    target = ["--target", ARM] if arm else []
    remap = f"--remap-path-prefix={Path.home()}=/build"
    if libs is None:
        env["CARGO_TARGET_DIR"] = str(work / "target")
        env["CARGO_ENCODED_RUSTFLAGS"] = remap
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
                *target,
            ],
            cwd=root,
            env=env,
            check=True,
        )
        libs = work / "target" / (ARM if arm else "") / "release"
    extract(work, env, "TASKS", "src/tasks.rs", "use super::", "impl Pool {")
    extract(work, env, "SIMPLE", "controls/main.rs", "fn top(", "fn depth(")
    extract(
        work,
        env,
        "OTHELLO_DRAW",
        "endgame/endgame.rs",
        "fn draw(",
        "#[derive(Default)]\nstruct Leaves",
    )
    extract(work, env, "GAME", "defaults/main.rs", "const CORNERS:", "fn play(")
    args = [
        *target,
        "--edition=2024",
        "--crate-name=recommend",
        "-O",
        "-Dwarnings",
        "-Cstrip=symbols",
        remap,
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={work}=/extract",
        "-L",
        f"dependency={libs / 'deps'}",
        HERE / "main.rs",
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        args.extend(["--extern", f"{name}={libs}/lib{name}.rlib"])
    out = work / ("recommend-arm" if arm else "recommend")
    if arm:
        link = work / "arm-link"
        link.write_text('#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n')
        link.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-local"),
        )
        args += ["-C", f"linker={link}", "-C", "linker-flavor=gcc"]
    if check:
        out = work / "tests"
        for flags in ([], ["--test"]):
            subprocess.run(
                ["clippy-driver", *args, *flags, "--emit=metadata", "--out-dir", work],
                env=env,
                check=True,
            )
        args.append("--test")
    subprocess.run(
        ["rustc", *args, f"--emit=dep-info={work / 'worker.d'},link", "-o", out],
        env=env,
        check=True,
    )
    if check:
        subprocess.run([out, "--test-threads=1"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--libs", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--arm", action="store_true")
    opts = parser.parse_args()
    build(
        opts.work.resolve(),
        opts.root.resolve(),
        opts.libs.resolve() if opts.libs else None,
        opts.arm,
        opts.check,
    )
