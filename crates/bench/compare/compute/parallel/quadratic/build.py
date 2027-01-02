"""Build the model search driver with the same instrumentation as segments."""
# usage: build.py --work DIR [--library FILE] [--check]

import argparse
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
load = runpy.run_path(str(HERE.parent / "segments" / "build.py"))["load"]


def build(work, check=False, library=None):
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
        redraw = load("redraw")
        redraw.panel = load("prediction")
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp)
            redraw.instrument(root, ROOT)
            subprocess.run(
                [
                    "rustc",
                    *flags,
                    f"--remap-path-prefix={root}=model",
                    "--crate-name=arbolearn",
                    "--crate-type=rlib",
                    "--cfg",
                    'feature="search"',
                    "src/lib.rs",
                    "-o",
                    library,
                ],
                cwd=root,
                env={**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"},
                check=True,
            )
    args = [
        *flags,
        "--extern",
        f"arbolearn={library}",
        "--crate-name=quadratic",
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
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--library", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.work, args.check, args.library)
