"""Compile a small replay worker plus a separate test against the current public API."""
# usage: python3 -BS build.py DEST [--arm LINKER]

import argparse
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[7]


def inventory():
    files = sorted(
        [*(ROOT / "src").rglob("*.rs"), *HERE.rglob("*.rs"), HERE / "build.py"]
    )
    return "".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n"
        for f in files
    )


def build(out, linker):
    out.mkdir(parents=True)
    taken = inventory()
    (out / "sources.sha256").write_text(taken)
    args = ["rustc", "--edition=2024", "-Dwarnings", "-O", "-Coverflow-checks=yes"]
    if linker:
        args += [
            "--target",
            "aarch64-unknown-linux-gnu",
            f"-Clinker={linker.resolve()}",
            "-Clinker-flavor=gcc",
        ]
    lib = out / "libarbolearn.rlib"
    subprocess.run(
        [
            *args,
            "--crate-name",
            "arbolearn",
            "--crate-type",
            "rlib",
            "--cfg",
            'feature="search"',
            ROOT / "src/lib.rs",
            "-o",
            lib,
        ],
        check=True,
    )
    subprocess.run(
        [
            *args,
            HERE / "check.rs",
            "--test",
            "--extern",
            f"arbolearn={lib}",
            "-o",
            out / "check",
        ],
        check=True,
    )
    subprocess.run([*args, HERE / "check.rs", "-o", out / "replay"], check=True)
    if taken != inventory():
        raise RuntimeError("source changed during build")
    print(hashlib.sha256(taken.encode()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--arm", type=Path)
    options = cli.parse_args()
    build(options.dest, options.arm)
