"""Compile the phase experiment with the frozen holdout definitions."""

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


def compile_worker(output, tests=False, lint=False):
    old = (HERE.parent / "holdout/worker.rs").read_text()
    # Both directories have the same parent, so all relative Rust paths stay valid.
    prefix, delimiter, _ = old.partition("fn main() -> io::Result<()> {")
    if not delimiter or not prefix.endswith("}\n\n"):
        raise ValueError("missing holdout definitions")
    source = prefix + (HERE / "worker.rs").read_text()
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *FLAGS,
            *(["--test"] if tests else []),
            "--crate-name",
            "phase",
            "-",
            "-o",
            output.resolve(),
        ],
        cwd=HERE,
        input=source.encode(),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lint", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "worker"
        compile_worker(binary, args.test, args.lint)
        if args.test:
            subprocess.run([binary, "--test-threads=1"], check=True)
