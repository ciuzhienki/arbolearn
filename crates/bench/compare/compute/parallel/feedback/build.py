"""Compile the independent learner and the oracle cross-check with rustc."""
# usage: python3 -BS build.py DIRECTORY [--arm LINKER]

import argparse
import hashlib
import os
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
FLAGS = ["--edition=2024", "-Dwarnings", "-O", "-Coverflow-checks=yes"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory():
    names = [
        p
        for folder in ("src", "examples/posterior")
        for p in (ROOT / folder).rglob("*.rs")
    ]
    names.extend(HERE.glob("*.rs"))
    names.extend(HERE / name for name in ("build.py", "schedule.py", "protocol.md"))
    return "".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in sorted(names))


def build(out, linker):
    out.mkdir(parents=True)
    (out / "inputs.sha256").write_text(inventory())
    flags = FLAGS.copy()
    if linker:
        flags.extend(
            [
                "--target",
                "aarch64-unknown-linux-gnu",
                f"-Clinker={linker.resolve()}",
                "-Clinker-flavor=gcc",
            ]
        )
    else:
        subprocess.run(
            ["rustc", *flags, HERE / "check.rs", "-o", out / "check"], check=True
        )
        data = subprocess.check_output(
            ["python3", "-BS", HERE / "oracle.py", "--fixtures"]
        )
        subprocess.run([out / "check"], input=data, check=True)
    lib = out / "libarbolearn.rlib"
    cfg = [
        s
        for feature in ("rl", "search", "learning")
        for s in ("--cfg", f'feature="{feature}"')
    ]
    subprocess.run(
        [
            "rustc",
            *flags,
            *cfg,
            "--crate-type",
            "rlib",
            "--crate-name",
            "arbolearn",
            ROOT / "src/lib.rs",
            "-o",
            lib,
        ],
        check=True,
    )
    subprocess.run(
        [
            "rustc",
            *flags,
            "--extern",
            f"arbolearn={lib}",
            HERE / "study.rs",
            "-o",
            out / "study",
        ],
        check=True,
    )
    if inventory() != (out / "inputs.sha256").read_text():
        raise ValueError("source files changed during compilation")
    compiler = subprocess.check_output(["rustc", "-vV"], text=True)
    (out / "build.txt").write_text(
        f"{platform.platform()}\n{sorted(os.sched_getaffinity(0))}\n{compiler}{flags}\n"
    )
    print("input fingerprint", sha(out / "inputs.sha256"))
    print("study", sha(out / "study"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", type=Path)
    args = parser.parse_args()
    build(args.out, args.arm)
