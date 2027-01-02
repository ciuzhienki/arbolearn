"""Compile the paired worker and an independent outcome counter."""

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


def replace(body, old, new):
    if body.count(old) != 1:
        raise ValueError("unexpected source layout")
    return body.replace(old, new)


def source():
    body, marker, _ = (
        (BASE / "missing/worker.rs").read_text().partition("struct History {")
    )
    if not marker:
        raise ValueError("missing masked training definitions")
    body = replace(body, "mod planning;", "")
    body = replace(
        body,
        "mod sampling;",
        '#[allow(dead_code)]\n#[path="../missing/sampling.rs"] mod sampling;',
    )
    body = replace(body, "mod task;", "mod regional;")
    body = replace(body, "type Clock = [u128; 34];", "")
    body = replace(
        body,
        "let a = greedy(q);",
        "assert!(q.iter().all(|v|v.is_finite())); let a = greedy(q);",
    )
    return body + (HERE / "worker.rs").read_text()


def counter():
    body = (BASE / "missing/count.rs").read_text()
    body = replace(
        body,
        "for _ in 0..2 {",
        "for span in if m == 2 { &[56][..] } else { &[252, 84, 252, 84][..] } {",
    )
    return replace(body, "0..336 / m", "0..span / m")


def build(output, *, counts=False, test=False, lint=False):
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *FLAGS,
            *(["--test"] if test else []),
            "--crate-name",
            "counter" if counts else "twins",
            "-",
            "-o",
            output.resolve(),
        ],
        cwd=HERE,
        input=(counter() if counts else source()).encode(),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lint", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "worker"
        build(exe, test=args.test, lint=args.lint)
        if args.test:
            subprocess.run([exe, "--test-threads=1"], check=True)
        else:
            build(Path(tmp) / "count", counts=True, lint=args.lint)
