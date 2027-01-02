"""Build from the measured source root, offline, with the search feature alone."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(work, source, arm, check):
    work.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, CARGO_PKG_RUST_VERSION="1.91", RAYON_NUM_THREADS="2")
    args = [
        "--edition=2024",
        "-Dwarnings",
        "-Cstrip=symbols",
        "-Ccodegen-units=1",
        f"--remap-path-prefix={source}=.",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    link = []
    if not check:
        args.append("-O")
    if arm:
        args.extend(["--target", "aarch64-unknown-linux-gnu"])
        shim = work / "arm-link"
        shim.write_text('#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n')
        shim.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "local"),
        )
        link = [f"-Clinker={shim}", "-Clinker-flavor=gcc"]
    lib = work / "libarbolearn.rlib"
    library = [
        "rustc",
        *args,
        "--crate-type=rlib",
        "--crate-name=arbolearn",
        "--cfg",
        'feature="search"',
        "src/lib.rs",
        f"--emit=dep-info={work / 'library.d'},link",
        "-o",
        str(lib),
    ]
    subprocess.run(library, env=env, cwd=source, check=True)
    worker = [*args, "--extern", f"arbolearn={lib}", str(HERE / "worker.rs")]
    if check:
        for extra in ([], ["--test"]):
            subprocess.run(
                [
                    "clippy-driver",
                    *worker,
                    *extra,
                    "--emit=metadata",
                    "--out-dir",
                    work,
                ],
                env=env,
                check=True,
            )
        worker.append("--test")
    exe = work / ("tests" if check else "worker")
    subprocess.run(["rustc", *worker, *link, "-o", exe], env=env, check=True)
    if check:
        subprocess.run([exe, "--test-threads=1"], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--source", type=Path, default=ROOT)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--arm", action="store_true")
    a = cli.parse_args()
    build(a.work.resolve(), a.source.resolve(), a.arm, a.check)
