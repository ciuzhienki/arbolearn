# usage: build.py --work DIR [--target arm|x86|native] [--check | --manifest]
"""Build the paired worker from the locked incremental search and its dependencies."""

import argparse
import hashlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent))

from increment import build as old

LOCAL = (
    "protocol.md",
    "commitments.json",
    "build.py",
    "main.rs",
    "package.py",
    "run.sh",
    "audit.py",
    "estimates.py",
    "review.py",
    "test_stop.py",
)
SHARED = (
    "increment/build.py",
    "increment/main.rs",
    "increment/schedule.rs",
    "increment/verify.py",
    "increment/analysis.py",
    "increment/study.py",
)


def inventory(core):
    paths = [
        ROOT / "Cargo.toml",
        ROOT / "src/root/_winner/avx.rs",
        *(ROOT / p for p in core),
        *(HERE.parent / name for name in (*old.HELPERS, *old.PYTHON, *SHARED)),
        *(HERE / name for name in LOCAL),
    ]
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
        for p in sorted(set(paths))
    )


def components():
    yield from old.helpers()
    code = (old.HERE / "main.rs").read_text()
    yield code[code.index("#[derive(Clone)]") : code.index("fn draw(")]
    body = code[code.index("struct Forecast {") : code.index("fn collect(")]
    # Reuse the complete measured decision. Only the integer gain scale now depends on the prior.
    signature = "risks: &[Table]"
    scale = "(SCALE / (i32::from(n) + 18))"
    if body.count(signature) != 2 or body.count(scale) != 1:
        raise ValueError("unexpected guard implementation")
    yield body.replace(signature, "risks: &Guard").replace(
        scale, "risks.scale[usize::from(n == 16)]"
    )


def build(work, target="native", check=False, manifest=False):
    if check and target != "native":
        raise ValueError("tests need a native build")
    work = work.resolve()
    lib = work / target
    lib.mkdir(exist_ok=True, parents=True)
    rust = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["rust-version"]
    planner = lib / "planner.rs"
    planner.write_text("\n".join(components()))
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(lib / "target"),
        CARGO_PKG_RUST_VERSION=rust,
        STOP_PLANNER=str(planner),
        ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
        ZIG_LOCAL_CACHE_DIR=str(lib / "zig-local"),
    )
    flags = [
        "--edition=2024",
        f"--remap-path-prefix={Path.home()}=/build",
        "-O",
        "-Ccodegen-units=1",
        "-Dwarnings",
    ]
    arch = {"x86": "x86_64", "arm": "aarch64"}.get(target)
    if arch:
        flags += ["--target", f"{arch}-unknown-linux-gnu"]
    core = ["rustc", "--crate-type=rlib", "--crate-name=arbolearn", *flags]
    for feature in ("default", "learning", "rl", "search"):
        core += ["--cfg", f'feature="{feature}"']
    deps = lib / "core.d"
    core += [f"--emit=link,dep-info={deps}", "--out-dir", lib, "src/lib.rs"]
    subprocess.run(core, check=True, cwd=ROOT, env=env)
    paths = deps.read_text().splitlines()[0].split(": ", 1)[1].split()
    if (
        not paths
        or "src/lib.rs" not in paths
        or any(not p.startswith("src/") for p in paths)
    ):
        raise ValueError("unexpected library dependencies")
    source = HERE / "source.sha256"
    if manifest:
        with source.open("x") as stream:
            stream.write(inventory(paths))
    elif not source.exists() or source.read_text() != inventory(paths):
        raise ValueError("measured sources changed")
    if arch:
        linker = lib / "link"
        linker.write_text(
            f'#!/bin/sh\nexec zig cc -target {arch}-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        flags += [f"-Clinker={linker}", "-Clinker-flavor=gcc", "-Cstrip=symbols"]
    flags += [
        "--extern",
        f"arbolearn={lib / 'libarbolearn.rlib'}",
        str(HERE / "main.rs"),
    ]
    output = lib / ("tests" if check else "stop")
    if check:
        flags += ["--test"]
    subprocess.run(
        ["clippy-driver" if check else "rustc", *flags, "-o", output],
        cwd=ROOT,
        env=env,
        check=True,
    )
    if check:
        subprocess.run([output, "--test-threads=1"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--target", choices=("native", "arm", "x86"), default="native")
    modes = parser.add_mutually_exclusive_group()
    for arg in ("check", "manifest"):
        modes.add_argument("--" + arg, action="store_true")
    build(**vars(parser.parse_args()))
