"""Build four shared trajectories and the two independent board checkers."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(WIDTH))

from proofs.build import support

FLAGS = ["--edition=2024", "-Dwarnings", "-O"]


def checkers(work):
    # Only the admitted root sizes change. Retain the complete independent solver.
    before = (WIDTH / "endgame/oracle.rs").read_text()
    after = before.replace("!(8..=10).contains(&empty)", "!matches!(empty, 5 | 9)")
    if before == after:
        raise ValueError("missing oracle restriction")
    adapted = work / "othello.rs"
    adapted.write_text(after)
    for task, file in (("othello", adapted), ("hex", WIDTH / "schedule/hex_check.rs")):
        subprocess.run(["rustc", *FLAGS, file, "-o", work / task], check=True)


def build(work, check):
    work.mkdir(parents=True, exist_ok=True)
    shared = work / "shared.rs"
    shared.write_text(support().replace('"9" =>', '"5" | "9" =>'))
    target = work / "target"
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_ENCODED_RUSTFLAGS=remap,
        CARGO_TARGET_DIR=str(target),
        CARGO_PKG_RUST_VERSION="1.91",
        CARGO_INCREMENTAL="0",
        SUPPORT=str(shared),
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
        check=True,
        cwd=ROOT,
        env=env,
    )
    binary = work / ("tests" if check else "recycle")
    dep = work / "inputs.d"
    subprocess.run(
        [
            "clippy-driver" if check else "rustc",
            *FLAGS,
            remap,
            "--extern",
            f"arbolearn={target / 'release/libarbolearn.rlib'}",
            "--test" if check else f"--emit=dep-info={dep},link",
            HERE / "recycle.rs",
            "-o",
            binary,
        ],
        check=True,
        env=env,
    )
    if check:
        subprocess.run([binary, "--test-threads=1"], check=True)
        return
    paths = {WIDTH / f for f in ("schedule/schedule.rs", "endgame/endgame.rs")}
    for f in (dep, target / "release/libarbolearn.d"):
        for name in f.read_text().splitlines()[0].split(": ", 1)[1].split():
            if Path(name) != shared:
                paths.add(Path(name).resolve())
    (work / "rust.txt").write_text(
        "".join(f"{p.relative_to(ROOT).as_posix()}\n" for p in sorted(paths))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.work.resolve(), args.check)
