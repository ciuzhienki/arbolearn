"""Bind a local objective to the original Double Q learner in memory."""

import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FLAGS = [
    "--edition",
    "2024",
    "-Dwarnings",
    "-C",
    "opt-level=3",
    "-C",
    "codegen-units=1",
]


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected occurrence count for {old}")
    return source.replace(old, new)


def source():
    learner = (BASE / "learn.rs").read_text()
    learner = once(
        learner,
        "pub fn advance(&mut self, batch:",
        "pub fn advance(&mut self, method: &mut crate::Method, batch:",
    )
    start = learner.index("            let labels = samples.map(")
    end = learner.index("            current[i].backward", start)
    # Reuse existing online predictions and target cache for all observed successors.
    learner = (
        learner[:start]
        + """
            let future = if i % 6 < 4 {
                let lo = i / 2 * 2 + 2;
                [lo, lo + 1].map(|next| {
                    let q = current[next].q;
                    let best = (1..ACTIONS).fold(0, |a, b| if q[b] > q[a] { b } else { a });
                    GAMMA * self.cached[next][best]
                })
            } else { [0.; 2] };
            let (metrics, slopes) = method.step(i, self.step, current[i].q, *samples, future);
    """
        + learner[end:]
    )
    learner = once(learner, "TRAIN * ACTIONS", "TRAIN * method.visible")
    loss = (BASE / "loss.rs").read_text()
    for name in ("weight", "add", "huber"):
        loss = once(loss, f"fn {name}(", f"pub fn {name}(")
    order, marker, _ = (
        (BASE / "missing/sampling.rs").read_text().partition("pub struct Generator")
    )
    if not marker:
        raise ValueError("missing mask generator")
    order = once(order, "fn order(", "pub fn order(")
    order = once(order, "use super::{TRAIN, Table};", "use super::TRAIN;")
    order = once(order, "use crate::task::{Sample, draw};", "use crate::task::draw;")
    generated = "".join(
        f"#[allow(dead_code)]\nmod {name} {{\n{body}\n}}\n"
        for name, body in (("loss", loss), ("learn", learner), ("sampling", order))
    )
    return generated + (HERE / "worker.rs").read_text()


def build(output, test=False, lint=False):
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *FLAGS,
            *(["--test"] if test else []),
            "--crate-name",
            "retarget",
            "-",
            "-o",
            output.resolve(),
        ],
        cwd=HERE,
        input=source().encode(),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lint", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "worker"
        build(exe, args.test, args.lint)
        if args.test:
            subprocess.run([exe, "--test-threads=1"], check=True)
