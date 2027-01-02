"""Attach the frozen search and credit kernels to the two map generators."""

import argparse
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEGMENTS = HERE.parent / "segments"
WAVES = HERE.parent / "waves"
WIDTH = HERE.parents[1] / "width"
ROOT = HERE.parents[5]


def adapter():
    # Keep the entire search function except for the two initial handles.
    text, delimiter, _ = (SEGMENTS / "main.rs").read_text().partition("fn main() {")
    assert delimiter
    edits = [
        ('#[path = "../../width/defaults/method.rs"]\n', ""),
        ("#[cfg(test)]\nmod tests;", ""),
        ("budget: usize, seed: u32)", "budget: usize, seed: u32, root: usize)"),
        ("&[(0, seed)]", "&[(root as u32, seed)]"),
        ("model.prediction((0, 0))", "model.prediction((root, 0))"),
    ]
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError(f"expected exactly one {before!r}")
        text = text.replace(before, after)
    return text + (HERE / "worker.rs").read_text()


def build(work, cached, lint):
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
    with tempfile.TemporaryDirectory(dir=work) as path:
        tree = Path(path)
        flags += [f"--remap-path-prefix={tree}=fronts"]
        if cached is None:
            load = runpy.run_path(str(SEGMENTS / "build.py"))["load"]
            redraw = load("redraw")
            redraw.panel = load("prediction")
            redraw.instrument(tree, ROOT)
            cached = tree / "libarbolearn.rlib"
            subprocess.run(
                [
                    "rustc",
                    *flags,
                    "--crate-name=arbolearn",
                    "--crate-type=rlib",
                    "--cfg",
                    'feature="search"',
                    "src/lib.rs",
                    "-o",
                    cached,
                ],
                cwd=tree,
                env={**os.environ, "CARGO_PKG_RUST_VERSION": "1.91"},
                check=True,
            )
        for source in [
            SEGMENTS / "kernel.rs",
            SEGMENTS / "layout.rs",
            WIDTH / "defaults/method.rs",
            WAVES / "world.rs",
            WAVES / "flat.rs",
        ]:
            shutil.copyfile(source, tree / source.name)
        (tree / "main.rs").write_text(adapter())
        args = [
            *flags,
            "--extern",
            f"arbolearn={cached.resolve()}",
            "--crate-name=fronts",
            "main.rs",
        ]
        if lint:
            subprocess.run(
                ["clippy-driver", *args, "--emit=metadata"], cwd=tree, check=True
            )
        binary = work / "fronts"
        subprocess.run(["rustc", *args, "-o", binary], cwd=tree, check=True)
        subprocess.run([binary, "--check"], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--cached", type=Path, help="matching instrumented rlib")
    cli.add_argument("--lint", action="store_true")
    args = cli.parse_args()
    build(args.work, args.cached, args.lint)
