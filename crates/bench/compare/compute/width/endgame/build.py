# usage: build.py --work DIR [--check]
"""Build or test the collector and independent verifier."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, check):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target = work / "target"
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_PKG_RUST_VERSION="1.91",
        CARGO_TARGET_DIR=str(target),
        CARGO_ENCODED_RUSTFLAGS=remap,
        CARGO_INCREMENTAL="0",
    )
    env.pop("RUSTFLAGS", None)
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--lib",
            "-j1",
            "-p",
            "arbolearn",
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    for name in ("endgame", "oracle"):
        src = HERE / f"{name}.rs"
        binary = work / (f"{name}-tests" if check else name)
        args = ["--edition=2024", "-O", "-Dwarnings", remap, src, "-o", binary]
        if name == "endgame":
            library = target / "release" / "libarbolearn.rlib"
            args.extend(["--extern", f"arbolearn={library}"])
        if check:
            subprocess.run(["clippy-driver", *args, "--test"], env=env, check=True)
            subprocess.run([binary, "--test-threads=1"], check=True)
        else:
            subprocess.run(["rustc", *args], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    build(**vars(parser.parse_args()))
