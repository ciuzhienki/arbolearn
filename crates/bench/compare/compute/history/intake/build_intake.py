"""Compile the existing learner with a probe coordinate and a separate target cache."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "twins"))
import build as paired

FLAGS = paired.FLAGS
replace = paired.replace


def source():
    prefix, marker, _ = paired.source().partition("struct Measurements {")
    if not marker:
        raise ValueError("unexpected worker layout")
    prefix = replace(
        prefix,
        "if row < TRAIN + TEST {",
        """if (TRAIN..TRAIN + TEST).contains(&row) && *crate::SCREEN.get().unwrap() {
            let i = row - TRAIN;
            let x = (19 + 2 * (i / 6)) as f64 / 68.;
            return [2.*x - 1., (i / 2 % 3) as f64 - 1., (i % 2 * 2) as f64 - 1.];
        }
        if row < TRAIN + TEST {""",
    )
    learn = (BASE / "learn.rs").read_text()
    learn = replace(
        learn,
        "pub fn advance(&mut self, batch:",
        """pub fn probe(&self, start: usize) -> [Row; 6] {
            std::array::from_fn(|i| if i < 2 {
                [0.; ACTIONS]
            } else {
                if start < TRAIN { self.cached[start + i] } else { Prediction::new(&self.target, start + i).q }
            })
        }
        pub fn advance(&mut self, probe: Option<(usize, &[Row; 6])>, batch:""",
    )
    learn = replace(
        learn,
        "let current: [_; TRAIN]",
        "let site = |i: usize| probe.map_or(i, |(start, _)| start + i % 6);"
        "let current: [_; TRAIN]",
    )
    learn = replace(learn, "new(&self.online, row)", "new(&self.online, site(row))")
    learn = replace(
        learn, "backward(&self.online, i,", "backward(&self.online, site(i),"
    )
    learn = replace(
        learn,
        "self.cached[next][best]",
        "probe.map_or(self.cached[next][best], |(_, q)| q[next%6][best])",
    )
    prefix = replace(
        prefix,
        '#[path = "../learn.rs"]\nmod learn;',
        "mod learn {\n" + learn + "\n}",
    )
    return prefix + (HERE / "worker.rs").read_text()


def build(exe, *, test=False, lint=False):
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *FLAGS,
            *(["--test"] if test else []),
            "--crate-name",
            "intake",
            "-",
            "-o",
            exe.resolve(),
        ],
        input=source().encode(),
        check=True,
        cwd=HERE,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lint", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "worker"
        build(binary, test=args.test, lint=args.lint)
        if args.test:
            subprocess.run([binary, "--test-threads=1"], check=True)
            subprocess.run([binary, "--ignored", "--test-threads=1"], check=True)


def prepare(folder):
    """Accept an explicitly staged pair of local executables on a CPU without Rust."""
    import hashlib
    import json
    import os
    import time

    if bundle := os.environ.get("INTAKE_ARTIFACTS"):
        root = Path(bundle).resolve()
        receipt = json.loads((root / "receipt.json").read_text())
        for name in ("worker", "counts"):
            if (
                hashlib.sha256((root / name).read_bytes()).hexdigest()
                != receipt["sha"][name]
            ):
                raise ValueError("changed binary")
        return root, receipt
    start = time.perf_counter()
    build(folder / "worker")
    paired.build(folder / "counts", counts=True)
    return folder, {
        "build_s": time.perf_counter() - start,
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
    }
