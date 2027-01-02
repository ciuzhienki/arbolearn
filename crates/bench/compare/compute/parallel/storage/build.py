"""Compile the storage driver against the shared search library."""
# usage: build.py --work DIR [--library FILE] [--check]

import argparse
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(work, library=None, check=False):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    flags = [
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    if library is None:
        library = work / "libarbolearn.rlib"
        load = runpy.run_path(str(HERE.parent / "segments/build.py"))["load"]
        shared = load("redraw")
        shared.panel = load("prediction")
        with tempfile.TemporaryDirectory(dir=work) as temp:
            shared.instrument(Path(temp), ROOT)
            subprocess.run(
                [
                    "rustc",
                    *flags,
                    f"--remap-path-prefix={temp}=model",
                    "--crate-name=arbolearn",
                    "--crate-type=rlib",
                    "--cfg",
                    'feature="search"',
                    "src/lib.rs",
                    "-o",
                    library,
                ],
                cwd=temp,
                env={**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"},
                check=True,
            )
    args = [
        *flags,
        "--extern",
        f"arbolearn={library}",
        "--crate-name=storage",
        HERE / "main.rs",
    ]
    if check:
        subprocess.run(
            ["clippy-driver", *args, "--test", "--emit=metadata", "--out-dir", work],
            check=True,
        )
        subprocess.run(["rustc", *args, "--test", "-o", work / "unit"], check=True)
        subprocess.run([work / "unit", "--test-threads=1"], check=True)
    subprocess.run(["rustc", *args, "-o", work / "worker"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--check", action="store_true")
    build(**vars(parser.parse_args()))
