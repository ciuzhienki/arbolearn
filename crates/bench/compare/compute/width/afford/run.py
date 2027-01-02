"""Run two deterministic counterexamples with the original game and search adapters."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def section(path, start, stop):
    contents = (HERE.parent / path).read_text()
    return contents[contents.index(start) : contents.index(stop)]


def support():
    return "".join(
        (
            section("endgame/endgame.rs", "fn draw(", "struct Trial"),
            section("schedule/schedule.rs", "impl Evaluator<Hex>", "fn limits("),
            section("schedule/hex_check.rs", "const ALL:", "fn wins("),
        )
    )


def run(work, check):
    work.mkdir(parents=True, exist_ok=True)
    source = work / "adapters.rs"
    source.write_text(support())
    target = work / "target"
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_PKG_RUST_VERSION="1.91",
        ADAPTERS=str(source),
    )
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
        cwd=ROOT,
        env=env,
        check=True,
    )
    binary = work / "counterexamples"
    subprocess.run(
        [
            "clippy-driver" if check else "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            "--extern",
            f"arbolearn={target / 'release/libarbolearn.rlib'}",
            HERE / "counterexamples.rs",
            "-o",
            binary,
        ],
        env=env,
        check=True,
    )
    subprocess.run([binary], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    run(options.work.resolve(), options.check)
