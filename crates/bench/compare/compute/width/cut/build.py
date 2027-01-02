"""Build a private study worker without changing any shared search source."""

import argparse
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
ROOT = HERE.parents[5]
SOURCE = runpy.run_path(str(WIDTH / "backups/build.py"))
change = SOURCE["base"].change


def instrument(tree):
    SOURCE["redraw"].instrument(tree, ROOT)
    root = tree / "src/search/_root"
    shutil.copyfile(HERE / "cut.rs", root / "cut.rs")
    change(
        tree / "src/search.rs",
        ("pub use _root::HalvingView;", "pub use _root::{HalvingView, cut};"),
    )
    change(
        root.with_suffix(".rs"),
        ("mod _play;", "mod _play;\npub mod cut;"),
    )
    change(
        root / "_ranking.rs", ("    scale: f64,\n}", "    pub(super) scale: f64,\n}")
    )
    change(
        root / "_quota.rs",
        ("    fn advance(&mut self,", "    pub(super) fn advance(&mut self,"),
        (
            "!h.advance(order, self.config.reconsider, |e| self.new_count(e))",
            "!self.cut_advance(&mut h, order, |e| self.new_count(e))",
        ),
        (
            "!h.advance(order, self.config.reconsider, count)",
            "!self.cut_advance(h, order, count)",
        ),
    )
    change(
        root / "_play.rs",
        (
            "Some((completed, q(i)?, edge))",
            "Some((completed, self.cut_play(edge, q(i)?, h, scale), edge))",
        ),
        (
            "Some((count(edge), t.q, edge))",
            "Some((count(edge), self.cut_play(edge, t.q, h, completed.scale), edge))",
        ),
    )


def materialize(tree):
    for name in [
        "main.rs",
        "../promises/controls.rs",
        "../promises/tasks.rs",
        "../backups/monitor.rs",
        "../backups/ship.rs",
        "../divisor/boxes.rs",
        "../defaults/method.rs",
    ]:
        shutil.copyfile(HERE / name, tree / Path(name).name)
    replace = ("out.played_action().unwrap()", "crate::played(&out)")
    change(
        tree / "boxes.rs",
        replace,
        ('"../../../../../../src/_testing/dots.rs"', '"src/_testing/dots.rs"'),
    )
    change(
        tree / "ship.rs", replace, ("crate::plan(root,", "crate::method::plan(root,")
    )


def build(work, check, linker=None):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CARGO_PKG_RUST_VERSION="1.91")
    with tempfile.TemporaryDirectory(dir=work) as folder:
        tree = Path(folder)
        instrument(tree)
        materialize(tree)
        flags = [
            "--edition=2024",
            "-Dwarnings",
            "-Ccodegen-units=1",
            "-Cstrip=symbols",
            f"--remap-path-prefix={Path.home()}=/build",
            f"--remap-path-prefix={ROOT}=.",
            f"--remap-path-prefix={tree}=.",
        ]
        if linker:
            flags.extend(
                ["--target=aarch64-unknown-linux-gnu", f"-Clinker={linker.resolve()}"]
            )
        if not check:
            flags.append("-O")

        def compile_with(tool, *args):
            subprocess.run([tool, *flags, *args], cwd=tree, env=env, check=True)

        compile_with(
            "rustc",
            "--crate-name=arbolearn",
            "--crate-type=rlib",
            '--cfg=feature="search"',
            "--emit=dep-info,link",
            "--out-dir",
            work,
            "src/lib.rs",
        )
        worker = ["--extern", f"arbolearn={work / 'libarbolearn.rlib'}"]
        if check:
            compile_with("clippy-driver", *worker, "main.rs", "--emit=metadata")
            test = [*worker, "--test", HERE / "checks.rs"]
            compile_with("clippy-driver", *test, "--emit=metadata")
        if check or linker:
            compile_with(
                "rustc", *worker, "--test", HERE / "checks.rs", "-o", work / "tests"
            )
        if check:
            subprocess.run([work / "tests", "--test-threads=1"], check=True)
        compile_with("rustc", *worker, "main.rs", "-o", work / "worker")
        binary = (work / "worker").read_bytes()
        if any(str(path).encode() in binary for path in (tree, ROOT, Path.home())):
            raise ValueError("private path in executable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--arm-linker", type=Path)
    args = parser.parse_args()
    build(args.work, args.check, args.arm_linker)
