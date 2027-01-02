"""Compile one private search intervention or run its unit tests."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MARK = "        let recovered = (!finite(sum)).then(|| self.decision_mean(node, sum));"
HOOK = """
        if node != self.root && self.agreement_value(node) {
            self.guard_mean(node);
            return;
        }
"""
BODY = """
    #[inline]
    fn agreement_value(&mut self, node: u32) -> bool {
        use crate::agreement::{Rule, active, alternative};
        let mode = active();
        if mode == Rule::Mean { return false; }
        let next = {
            let parent = self.store.node(node).unwrap();
            let stats = &self.store.stats;
            let rows = self.store.touched(node).filter_map(|i| {
                let count = *stats.visits.get(i)?;
                if count == 0 { None } else { Some((count, *stats.q.get(i)?)) }
            });
            let count = parent.count.checked_sub(1).expect("missing prediction");
            alternative(mode, parent.eval, parent.player, count, rows)
        };
        if let Some(value) = next {
            self.store.node_mut(node).unwrap().mean = value;
            return true;
        }
        false
    }
"""


def patched(work, source):
    """Fail closed when either the cache entry or the enclosing implementation changes."""
    src = work / "src"
    shutil.copytree(source / "src", src)
    shutil.copyfile(HERE / "backup.rs", src / "agreement.rs")
    with (src / "lib.rs").open("a") as f:
        f.write("\npub mod agreement;\n")
    mean = src / "search/_backup/_mean.rs"
    text = mean.read_text()
    heading = "impl<G: Environment> Search<G> {"
    if text.count(MARK) != 1 or text.count(heading) != 1:
        raise ValueError("unexpected decision cache")
    mean.write_text(text.replace(heading, heading + BODY).replace(MARK, HOOK + MARK))


def build(work, source=ROOT, *, arm=False, check=False):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = Path(source).resolve()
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
    if not check:
        args.append("-O")
    link = []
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
    with TemporaryDirectory(dir=work) as tree:
        root = Path(tree)
        patched(root, source)
        lib = root / "libarbolearn.rlib"
        features = [
            f'--cfg=feature="{f}"' for f in ("default", "learning", "rl", "search")
        ]
        args.append(f"--remap-path-prefix={tree}=.")
        library = [
            *args,
            *features,
            "--crate-type=rlib",
            "--crate-name=arbolearn",
            "src/lib.rs",
            "-o",
            str(lib),
        ]
        subprocess.run(["rustc", *library], env=env, cwd=root, check=True)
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
                        tree,
                    ],
                    env=env,
                    check=True,
                )
            subprocess.run(
                ["rustc", *worker, "-o", work / "worker"], env=env, check=True
            )
            worker.append("--test")
        exe = work / ("tests" if check else "worker")
        subprocess.run(["rustc", *worker, *link, "-o", exe], env=env, check=True)
        if check:
            subprocess.run([exe, "--test-threads=1"], check=True)
    return exe


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--source", type=Path, default=ROOT)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--arm", action="store_true")
    a = cli.parse_args()
    build(a.work, a.source, arm=a.arm, check=a.check)
