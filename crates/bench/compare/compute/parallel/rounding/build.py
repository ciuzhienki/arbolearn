"""Build the CPU replay using the locked, offline device dependencies."""

import os
import subprocess
from argparse import ArgumentParser
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent


def build(work):
    work.mkdir(exist_ok=True, parents=True)
    waves = run_path(str(HERE.parent / "waves/build.py"))
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(work.resolve() / "target"))
    host = subprocess.check_output(["rustc", "-vV"], text=True).split("host: ")[1]
    libs = waves["libraries"](env, host.splitlines()[0], False)
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            *libs,
            HERE / "replay.rs",
            "-o",
            work / "replay",
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    build(parser.parse_args().work)
