"""Compile the registered backup and the new private adapters."""
# usage: python3 -BS build.py --work DIR [--check]

import argparse
import importlib.util
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
ROOT = HERE.parents[5]


def load(folder):
    source = WIDTH / folder / "build.py"
    spec = importlib.util.spec_from_file_location(folder, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load("prediction")
redraw = load("redraw")
redraw.panel = base


def materialize(dst):
    """Refuse missing or repeated replacement anchors."""

    def path(name):
        return json.dumps(str((WIDTH / name).resolve()))

    def generate(name, *items):
        source = WIDTH / name
        text = base.substitute(source.read_text(), items)
        (dst / source.name).write_text(text)

    monitor = [
        ("driver::{self, Evaluated", "driver::{Evaluated"),
        ("driver::single_until(", "crate::monitor::single_until("),
    ]
    limit = (
        "matches!(out.stop_reason(), Some(StopReason::Budget)",
        "crate::monitor::limited() || matches!(out.stop_reason(), Some(StopReason::Budget)",
    )
    generate(
        "agreement/panels.rs",
        *monitor,
        limit,
        ('"../defaults/method.rs"', path("defaults/method.rs")),
        ('"../../../src"', path("../../src")),
    )
    generate(
        "divisor/boxes.rs",
        *monitor,
        limit,
        (
            '"../../../../../../src/_testing/dots.rs"',
            path("../../../../../src/_testing/dots.rs"),
        ),
    )
    generate(
        "divisor/jobs.rs",
        *monitor,
        (
            "assert_eq!(out.visits(), (u64::from(visits), u64::from(visits)));",
            "if !crate::monitor::limited() { assert_eq!(out.visits(), (u64::from(visits), u64::from(visits)));",
        ),
        (
            "assert_eq!(out.stop_reason(), Some(StopReason::Budget));",
            "assert_eq!(out.stop_reason(), Some(StopReason::Budget)); }",
        ),
        ("visits: u64::from(visits),", "visits: out.visits().0,"),
    )
    generate(
        "divisor/worker.rs",
        ("mod checks;", f"#[path={path('backups/checks.rs')}] mod checks;"),
        (
            "mod boxes;",
            f"#[path={path('backups/monitor.rs')}] mod monitor;\n#[path={path('backups/ship.rs')}] mod ship;\nmod boxes;",
        ),
        ('"../defaults/method.rs"', path("defaults/method.rs")),
        ('#[path = "../agreement/panels.rs"]', ""),
        ("quotients::{Method, select}", "redraw::select"),
        ("Queue(jobs::Panel),", "Queue(jobs::Panel),\n    Ship(ship::Panel),"),
        (
            '"J" => Self::Queue(jobs::Panel::new(seed)),',
            '"J" => Self::Queue(jobs::Panel::new(seed)),\n            "R" => Self::Ship(ship::Panel::new(seed)),',
        ),
        (
            "Self::Queue(p) => p.solve(),",
            "Self::Queue(p) => p.solve(),\n            Self::Ship(p) => p.solve(),",
        ),
        (
            "Self::Queue(p) => p.describe(0),",
            "Self::Queue(p) => p.describe(0),\n            Self::Ship(p) => p.describe(),",
        ),
        (
            "Self::Queue(g) => g.play(0, key, informed, rich, b, root),",
            "Self::Queue(g) => g.play(0, key, informed, rich, b, root),\n            Self::Ship(g) => g.play(key, informed, rich, b, root),",
        ),
        (
            """        let (rule, root) = match method {
            "W16" => (Method::Webster, "T16"),
            "W4" => (Method::Webster, "T4"),
            "M16" => (Method::Mode, "T16"),
            "M4" => (Method::Mode, "T4"),
            "Z" | "T16" | "T4" | "U16" | "V16" | "P16" | "Q16" | "R16" | "G16" => {
                (Method::Tracking, method)
            }
            _ => panic!("unregistered allocator"),
        };""",
            "        let start = Instant::now();\n        let (rule, root) = monitor::setting(method,matches!(self, Self::Ship(_)));",
        ),
        (
            "        let start = Instant::now();\n        select(rule);",
            "        select(rule);",
        ),
        ('\\t{ns}",', '\\t{}\\t{}\\t{ns}",'),
        (
            "p.admitted, p.tried, p.peak",
            "p.admitted, p.tried, p.peak, monitor::reason(p), monitor::first_limit()",
        ),
    )


def build(work, check):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CARGO_PKG_RUST_VERSION="1.91", RAYON_NUM_THREADS="1")
    with TemporaryDirectory(dir=work) as folder:
        tree = Path(folder).resolve()
        materialize(tree)
        redraw.instrument(tree, ROOT)
        # More specific prefixes must come last. Exclude local paths from the worker.
        common = [
            "--edition=2024",
            "-Dwarnings",
            "-Ccodegen-units=1",
            "-Cstrip=symbols",
            f"--remap-path-prefix={Path.home()}=/build",
            f"--remap-path-prefix={ROOT}=.",
            f"--remap-path-prefix={tree}=.",
        ]
        if not check:
            common.append("-O")

        def compile_with(tool, *args):
            subprocess.run([tool, *common, *args], cwd=tree, env=env, check=True)

        features = [
            f'--cfg=feature="{x}"' for x in ("default", "search", "learning", "rl")
        ]
        compile_with(
            "rustc",
            "--crate-name=arbolearn",
            "--crate-type=rlib",
            *features,
            "src/lib.rs",
        )
        worker = ["--extern", "arbolearn=libarbolearn.rlib", "worker.rs"]
        if check:
            for mode in ([], ["--test"]):
                compile_with("clippy-driver", *worker, *mode, "--emit=metadata")
            compile_with("rustc", *worker, "--test", "-o", work / "tests")
            subprocess.run([work / "tests", "--test-threads=1"], check=True)
        compile_with("rustc", *worker, "-o", work / "worker")
        binary = (work / "worker").read_bytes()
        if any(str(path).encode() in binary for path in (tree, ROOT, Path.home())):
            raise ValueError("local build path in executable")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.work, args.check)
