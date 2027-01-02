"""Build the collector and both independent exact game checkers."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WIDTH = HERE.parent
ORACLES = {"9": WIDTH / "endgame/oracle.rs", "hex": WIDTH / "schedule/hex_check.rs"}
SOURCES = [WIDTH / "endgame/endgame.rs", WIDTH / "schedule/schedule.rs"]


def support():
    othello, schedule = (src.read_text() for src in SOURCES)
    return (
        othello[othello.index("fn draw(") : othello.index("struct Trial")]
        + schedule[schedule.index("impl Evaluator<Hex>") : schedule.index("fn limits(")]
    )


def build(work, release, check):
    work.mkdir(parents=True, exist_ok=True)
    shared = work / "shared.rs"
    shared.write_text(support())
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_PKG_RUST_VERSION="1.91",
        SHARED=str(shared),
        CARGO_ENCODED_RUSTFLAGS=remap,
        CARGO_TARGET_DIR=str(work / "target"),
        CARGO_INCREMENTAL="0",
    )
    env.pop("RUSTFLAGS", None)
    if release is None:
        release = work / "target/release"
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
    flags = [
        "--edition=2024",
        "-Dwarnings",
        "-O",
        "-Cstrip=symbols",
        "-Ccodegen-units=1",
        remap,
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={work}=generated",
    ]
    dep = work / "contest.d"
    inputs = {*SOURCES, *ORACLES.values()}
    for name, source in {"contest": HERE / "contest.rs", **ORACLES}.items():
        opts = []
        if name == "contest":
            opts += ["--extern", f"arbolearn={release / 'libarbolearn.rlib'}"]
            if not check:
                opts += [f"--emit=dep-info={dep},link"]
        output = work / (f"test-{name}" if check else name)
        subprocess.run(
            [
                "clippy-driver" if check else "rustc",
                *flags,
                *opts,
                *(["--test"] if check else []),
                source,
                "-o",
                output,
            ],
            env=env,
            check=True,
        )
        if check:
            subprocess.run([output, "--test-threads=1"], check=True)
    if not check:
        for file in [release / "libarbolearn.d", dep]:
            for item in file.read_text().splitlines()[0].split(": ", 1)[1].split():
                if Path(item) != shared:
                    inputs.add(Path(item).resolve())
        (work / "rust.txt").write_text(
            "".join(f"{p.relative_to(ROOT).as_posix()}\n" for p in sorted(inputs))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--release", type=Path, help="reuse an identical release build")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.work.resolve(), args.release, args.check)
