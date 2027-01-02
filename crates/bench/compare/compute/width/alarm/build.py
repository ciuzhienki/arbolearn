"""Build an offline CPU worker. Keep crate artifacts in the specified scratch area."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hashes(folder, names):
    return "".join(
        f"{digest((folder / name).read_bytes())}  {name}\n" for name in sorted(names)
    )


def build(work, check):
    work = work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    target = work / "target"
    env = dict(
        os.environ,
        CARGO_PKG_RUST_VERSION="1.91",
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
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
    output = work / ("tests" if check else "alarm")
    dep = work / "worker.d"
    lib = target / "release/libarbolearn.rlib"
    subprocess.run(
        [
            "clippy-driver" if check else "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            "--extern",
            f"arbolearn={lib}",
            "--test" if check else f"--emit=dep-info={dep},link",
            HERE / "alarm.rs",
            "-o",
            output,
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    if check:
        subprocess.run([output, "--test-threads=1"], check=True)
        return
    paths = {"Cargo.toml", "Cargo.lock"}
    for source in (dep, lib.with_suffix(".d")):
        for file in source.read_text().splitlines()[0].split(": ", 1)[1].split():
            paths.add((ROOT / file).resolve().relative_to(ROOT).as_posix())
    (work / "compiled.sha256").write_text(hashes(work, ["alarm"]) + hashes(ROOT, paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.work, args.check)
