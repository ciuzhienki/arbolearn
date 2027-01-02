"""Build the worker with the existing generators, rollouts, and record writer."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def support():
    othello = (HERE.parent / "endgame/endgame.rs").read_text()
    schedule = (HERE.parent / "schedule/schedule.rs").read_text()
    return (
        othello[othello.index("fn draw(") : othello.index("struct Trial")]
        + schedule[schedule.index("impl Evaluator<Hex>") : schedule.index("fn limits(")]
        + schedule[schedule.index("fn collect(") : schedule.index("#[cfg(test)]")]
        .replace('b"01234567"', 'b"0123"')
        .replace('"9" | "10" =>', '"9" =>')
    )


def build(work, check):
    target = work / "target"
    work.mkdir(parents=True, exist_ok=True)
    shared = work / "shared.rs"
    shared.write_text(support())
    remap = f"--remap-path-prefix={Path.home()}=/build"
    env = dict(
        os.environ,
        CARGO_PKG_RUST_VERSION="1.91",
        CARGO_TARGET_DIR=str(target),
        CARGO_ENCODED_RUSTFLAGS=remap,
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
        env=env,
        cwd=ROOT,
        check=True,
    )
    deps = work / "worker.d"
    output = work / ("unit" if check else "proofs")
    subprocess.run(
        [
            "clippy-driver" if check else "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            remap,
            "--extern",
            f"arbolearn={target / 'release/libarbolearn.rlib'}",
            *(["--test"] if check else [f"--emit=dep-info={deps},link"]),
            HERE / "proofs.rs",
            "-o",
            output,
        ],
        env=env,
        check=True,
    )
    if check:
        subprocess.run([output, "--test-threads=1"], check=True)
        return
    inputs = {HERE.parent / f for f in ("endgame/endgame.rs", "schedule/schedule.rs")}
    for dep in (deps, target / "release/libarbolearn.d"):
        for word in dep.read_text().splitlines()[0].split(": ", 1)[1].split():
            if Path(word) != shared:
                inputs.add(Path(word).resolve())
    paths = sorted(p.relative_to(ROOT).as_posix() for p in inputs)
    (work / "rust.txt").write_text("".join(f"{p}\n" for p in paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.work.resolve(), args.check)
