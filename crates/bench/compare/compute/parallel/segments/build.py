"""Compile the credit interval worker against the frozen library instrumentation."""

import argparse
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WIDTH = HERE.parents[1] / "width"


def load(name):
    spec = importlib.util.spec_from_file_location(name, WIDTH / name / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(work, check=False, arm=False):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    redraw = load("redraw")
    redraw.panel = load("prediction")
    flags = [
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    if arm:
        flags += ["--target=aarch64-unknown-linux-gnu"]
    lib = work / ("libarbolearn-arm.rlib" if arm else "libarbolearn.rlib")
    with tempfile.TemporaryDirectory(dir=work) as folder:
        tree = Path(folder)
        redraw.instrument(tree, ROOT)
        subprocess.run(
            [
                "rustc",
                *flags,
                f"--remap-path-prefix={tree}=model",
                "--crate-name=arbolearn",
                "--crate-type=rlib",
                "--cfg",
                'feature="search"',
                "src/lib.rs",
                "-o",
                lib,
            ],
            cwd=tree,
            env={**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"},
            check=True,
        )
    args = [
        *flags,
        "--extern",
        f"arbolearn={lib}",
        "--crate-name=segments",
        HERE / "main.rs",
    ]
    if check:
        test = [*args, "--test"]
        subprocess.run(
            ["clippy-driver", *test, "--emit=metadata", "--out-dir", work], check=True
        )
        subprocess.run(["rustc", *test, "-o", work / "unit"], check=True)
        subprocess.run([work / "unit", "--test-threads=1"], check=True)
    env = os.environ.copy()
    if arm:
        linker = work / "arm-link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "zig-tmp"),
        )
        args += [f"-Clinker={linker}", "-Clinker-flavor=gcc"]
    binary = work / ("segments-arm" if arm else "segments")
    subprocess.run(["rustc", *args, "-o", binary], check=True, env=env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--arm", action="store_true")
    args = cli.parse_args()
    build(args.work, args.check, args.arm)
