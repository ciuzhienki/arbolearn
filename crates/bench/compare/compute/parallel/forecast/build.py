"""Build a private copy of the fronts adapter with sink counters and a fixed MLP."""

import argparse
import hashlib
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PARALLEL = HERE.parent
NEURAL = PARALLEL / "neural"


def adapter():
    fronts = runpy.run_path(str(PARALLEL / "fronts/build.py"))
    code, mark, _ = fronts["adapter"]().partition("fn check() {")
    if not mark:
        raise ValueError("missing search prefix")
    # Count every forecast directed at the sink, including its first occurrence.
    for before, after in [
        ("    padding: usize,", "    padding: usize,\n    zero: usize,"),
        ("    padding: 0,", "    padding: 0,\n        zero: 0,"),
        (
            "let e = s * self.t.width + input.action;",
            "let e = s * self.t.width + input.action;\n            self.zero += usize::from(self.t.table[e] as usize + 1 == self.t.edges/self.t.width);",
        ),
        ("-> (Output, usize)", "-> (Output, usize, usize)"),
        (
            "return (buf.output(t, 0), padding);",
            """let zero = buf.tree[n..2*n].iter().filter(|&&state| state as usize + 1 == t.edges/t.width).count();
        return (buf.output(t, 0), padding, zero);""",
        ),
        ("        model.padding,", "        model.padding,\n        model.zero,"),
    ]:
        if code.count(before) != 1:
            raise ValueError(f"expected one {before!r}")
        code = code.replace(before, after)
    return code + (HERE / "worker.rs").read_text()


def flags():
    return [
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]


def library(tree):
    load = runpy.run_path(str(PARALLEL / "segments/build.py"))["load"]
    redraw = load("redraw")
    redraw.panel = load("prediction")
    redraw.instrument(tree, ROOT)
    lib = tree / "libarbolearn.rlib"
    subprocess.run(
        [
            "rustc",
            *flags(),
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
    return lib


def build(work, cached, lint, trainer):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target = "-Ctarget-feature=+avx2,+fma"
    with tempfile.TemporaryDirectory(dir=work) as folder:
        tree = Path(folder)
        lib = cached.resolve() if cached else library(tree)
        if cached:
            expected_sha256 = (
                "5a208f02c4b610c8732cda2a17d2881bad13ad42e4db830f9169ebd788af38a5"
            )
            with lib.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected_sha256:
                    raise ValueError("unexpected instrumented library")

        for name in [
            "segments/kernel.rs",
            "segments/layout.rs",
            "waves/world.rs",
            "waves/flat.rs",
            "neural/model.rs",
            "../width/defaults/method.rs",
        ]:
            shutil.copyfile(PARALLEL / name, tree / Path(name).name)
        (tree / "main.rs").write_text(adapter())
        args = [
            *flags(),
            target,
            f"--remap-path-prefix={tree}=forecast",
            "--extern",
            f"arbolearn={lib}",
            "--crate-name=forecast",
            "main.rs",
        ]
        if lint:
            subprocess.run(
                ["clippy-driver", *args, "--emit=metadata"], cwd=tree, check=True
            )
        subprocess.run(["rustc", *args, "-o", work / "forecast"], cwd=tree, check=True)
    if trainer:
        subprocess.run(
            [
                "rustc",
                *flags(),
                "--target=x86_64-unknown-linux-gnu",
                target,
                "-Ccodegen-units=1",
                "-Coverflow-checks=yes",
                NEURAL / "train.rs",
                "-o",
                work / "train",
            ],
            check=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--cached", type=Path, help="fronts instrumented rlib")
    cli.add_argument("--lint", action="store_true")
    cli.add_argument(
        "--trainer",
        action="store_true",
        help="also compile the frozen neural training program",
    )
    opt = cli.parse_args()
    build(opt.work, opt.cached, opt.lint, opt.trainer)
