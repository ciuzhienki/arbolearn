"""Build the Othello pilot with the earlier regression and command reader."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashes(path, names):
    return "".join(
        f"{sha((path / name).read_bytes())}  {name}\n" for name in sorted(names)
    )


def build(work, check):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = HERE.parent / "verify/verify.rs"
    text = source.read_text()
    shared = work / "shared.rs"
    shared.write_text(
        text[text.index("use arbolearn::") : text.index("fn search(")]
        + text[text.index("fn main()") : text.index("#[cfg(test)]")]
    )
    target = work / "target"
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_PKG_RUST_VERSION="1.91",
        SHARED=str(shared),
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "-j1",
            "--lib",
            "-p",
            "arbolearn",
        ],
        env=env,
        cwd=ROOT,
        check=True,
    )
    dep = work / "worker.d"
    out = work / ("tests" if check else "respond")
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
            HERE / "respond.rs",
            "-o",
            out,
        ],
        env=env,
        cwd=ROOT,
        check=True,
    )
    if check:
        subprocess.run([out, "--test-threads=1"], check=True)
        return
    names = {"Cargo.lock", "Cargo.toml", source.relative_to(ROOT).as_posix()}
    for path in (dep, lib.with_suffix(".d")):
        for name in path.read_text().splitlines()[0].split(": ", 1)[1].split():
            item = (ROOT / name).resolve()
            if item != shared:
                names.add(item.relative_to(ROOT).as_posix())
    (work / "compiled.sha256").write_text(
        hashes(work, ["respond"]) + hashes(ROOT, names)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--check", action="store_true")
    build(**vars(p.parse_args()))
