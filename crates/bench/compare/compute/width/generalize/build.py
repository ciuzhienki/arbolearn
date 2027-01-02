# usage: build.py --work DIR [--check]
"""Build the transfer worker with the original gain regressions and scheduler."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, check):
    work = work.resolve()
    target = work / "target"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0")
    for override in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"):
        env.pop(override, None)
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env["CARGO_ENCODED_RUSTFLAGS"] = remap
    source = (HERE.parent / "floor/main.rs").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "00c7c9ff8347d9d6a89ab0f7b6591690c60d9c3309c9deb42a3f8e958849c765"
    ):
        raise ValueError("the registered scheduler changed")
    work.mkdir(parents=True, exist_ok=True)
    scheduler = work / "transfer-scheduler.rs"
    scheduler.write_bytes(
        source[source.index(b"fn gains(") : source.index(b"fn assign(")]
    )
    env["TRANSFER_SCHEDULER"] = str(scheduler)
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
            "-p",
            "arbolearn-envs",
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    libs = target / "release"
    flags = [
        "--edition=2024",
        remap,
        "--crate-name",
        "transfer",
        "-O",
        "-Dwarnings",
        "-L",
        f"dependency={libs}",
        str(HERE / "main.rs"),
    ]
    for name in ("arbolearn", "arbolearn_envs"):
        flags += ["--extern", f"{name}={libs / f'lib{name}.rlib'}"]
    binary = work / ("transfer-tests" if check else "transfer-run")
    if check:
        flags.append("--test")
    subprocess.run(
        ["clippy-driver" if check else "rustc", *flags, "-o", binary],
        env=env,
        check=True,
    )
    if check:
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    build(**vars(parser.parse_args()))
