"""Exercise the actual scalar code against materialized weights in a disposable build."""
# usage: python3 -BS support.py NEW_DIRECTORY

import argparse
import os
import subprocess
from pathlib import Path

from stage import DEVICE, HERE, LEAN, apply, candidate, control, require, sha, signature


def check(tree, *, visits=False):
    original = HERE.parent / "wavefront/support.rs"
    require(
        sha(original.read_bytes())
        == "bfa5b848337911651af8ec87d42604f21095bc5dd81794ace4d0c7b654f19528",
        "support fixture",
    )
    inputs = control(tree)
    candidate(tree, inputs)
    test = original.read_text()
    if visits:
        kernel = tree / DEVICE / "kernel"
        reference = (kernel / "expectation.rs").read_text()
        apply(tree, False, visits=True)
        require(signature(tree, inputs) == LEAN, "incorrect visit reader")
        (kernel / "materialized.rs").write_text(reference)
        with (tree / DEVICE / "kernel.rs").open("a") as root:
            root.write("\n#[allow(dead_code)]\nmod materialized;\n")
        # Count one initial prediction plus all linked visits. Use the old materialized expectation even on cancellation.
        test = test.replace(
            "for code in 0..",
            """tree[1 + 4 * d.n] = 1 + (0..3)
                        .map(|a| tree[2 + a + 4 * d.n]).sum::<u32>();
                    for code in 0..""",
        ).replace("reference = expected(", "reference = super::materialized::expected(")
    with (tree / DEVICE / "kernel/revalue.rs").open("a") as out:
        out.write("\n#[test]\n" + test)
    run = subprocess.run(
        [
            "cargo",
            "test",
            "--offline",
            "--locked",
            "--lib",
            "--manifest-path",
            tree / "crates/device/Cargo.toml",
            "kernel::revalue::",
            "--",
            "--nocapture",
        ],
        env=dict(os.environ, CARGO_TARGET_DIR=str(tree.parent / "support-target")),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    print(run.stdout)
    require("153664 comparisons, 38968 direct reads" in run.stdout, "support coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("--visits", action="store_true")
    args = parser.parse_args()
    check(args.tree.resolve(), visits=args.visits)
