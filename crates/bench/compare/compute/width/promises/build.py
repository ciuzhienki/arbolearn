"""Build the worker offline with the earlier W/M instrumentation."""

import argparse
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(work, *, check=False):
    load = runpy.run_path(str(HERE.parents[1] / "parallel/segments/build.py"))["load"]
    redraw = load("redraw")
    redraw.panel = load("prediction")
    env = {**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"}
    flags = [
        "--edition=2024",
        "-Dwarnings",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    work = work.resolve()
    work.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        tree = Path(temp)
        redraw.instrument(tree, ROOT)
        args = [
            "--crate-name=arbolearn",
            "--crate-type=rlib",
            "--cfg",
            'feature="search"',
            "src/lib.rs",
        ]
        cache = work / "libarbolearn.rlib"
        subprocess.run(
            ["rustc", *flags, *args, "--emit=dep-info,link", "--out-dir", work],
            cwd=tree,
            env=env,
            check=True,
        )
    args = ["--extern", f"arbolearn={cache}", HERE / "main.rs"]
    if check:
        subprocess.run(
            ["clippy-driver", *flags, *args, "--emit=metadata", "--out-dir", work],
            env=env,
            check=True,
        )
    subprocess.run(["rustc", *flags, *args, "-o", work / "screen"], env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.work, check=args.check)
