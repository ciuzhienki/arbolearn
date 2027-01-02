"""Build the ordered coverage worker without changing the original learner or studies."""

import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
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
        raise ValueError(f"expected one occurrence of {old}")
    return source.replace(old, new)


def source():
    learner = (HERE.parent / "learn.rs").read_text()
    # The upstream training loop has a private target cache. Inject only the action lookup.
    learner = once(
        learner,
        "pub fn advance(&mut self, batch:",
        "pub fn advance(&mut self, rule: &mut crate::Bootstrap, batch:",
    )
    learner = once(
        learner,
        "GAMMA * self.cached[next][best]",
        "GAMMA * self.cached[next][rule.select(next, q, best)]",
    )
    old = (HERE.parent / "missing/worker.rs").read_text()
    prefix, boundary, _ = old.partition("struct History {")
    if not boundary:
        raise ValueError("missing worker definitions")
    prefix = once(
        prefix, '#[path = "../learn.rs"]\nmod learn;', "mod learn {\n" + learner + "\n}"
    )
    for name in ("planning", "sampling"):
        prefix = once(
            prefix,
            f"mod {name};",
            f'#[allow(dead_code)]\n#[path = "../missing/{name}.rs"]\nmod {name};',
        )
    prefix = once(prefix, "type Clock = [u128; 34];", "")
    prefix = once(
        prefix,
        "let a = greedy(q);",
        "assert!(q.iter().all(|v|v.is_finite())); let a = greedy(q);",
    )
    return prefix + (HERE / "worker.rs").read_text()


def compile_worker(output, tests=False, lint=False):
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *FLAGS,
            *(["--test"] if tests else []),
            "--crate-name",
            "coverage",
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
    with tempfile.TemporaryDirectory() as temp:
        worker = Path(temp) / "worker"
        compile_worker(worker, args.test, args.lint)
        if args.test:
            # Each test process owns its task's anchor lock.
            for flag in ("--skip", "--exact"):
                subprocess.run(
                    [worker, "--test-threads=1", flag, "reference_updates"], check=True
                )
