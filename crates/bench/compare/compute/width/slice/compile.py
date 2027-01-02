"""Build and record only the Rust dependencies of the midgame worker."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(work, check, portable):
    target = work / "target"
    work.mkdir(parents=True, exist_ok=True)
    remap = [
        f"--remap-path-prefix={Path.home()}=toolchain",
        f"--remap-path-prefix={ROOT}=.",
    ]
    env = dict(
        os.environ,
        CARGO_PKG_RUST_VERSION="1.91",
        CARGO_TARGET_DIR=str(target),
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(remap),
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
        env=env,
        cwd=ROOT,
        check=True,
    )
    original = HERE.parent / "verify/verify.rs"
    source = original.read_text()
    shared = work / "shared.rs"
    shared.write_text(
        source[source.index("use arbolearn::") : source.index("fn collect(")]
        + source[source.index("fn main()") : source.index("#[cfg(test)]")]
    )
    env["SHARED"] = str(shared)
    deps = work / "worker.d"
    output = work / ("unit" if check else "slice")
    linker_flags = []
    if portable:
        linker = work / "linker"
        linker.write_text('#!/bin/sh\nexec zig cc -target x86_64-linux-gnu.2.31 "$@"\n')
        linker.chmod(0o700)
        env["ZIG_GLOBAL_CACHE_DIR"] = str(work / "zig-cache")
        linker_flags = [f"-Clinker={linker}", "-Clinker-flavor=gcc", "-Cstrip=symbols"]
    subprocess.run(
        [
            "clippy-driver" if check else "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            *remap,
            *linker_flags,
            "--extern",
            f"arbolearn={target / 'release/libarbolearn.rlib'}",
            *(["--test"] if check else [f"--emit=dep-info={deps},link"]),
            HERE / "slice.rs",
            "-o",
            output,
        ],
        env=env,
        check=True,
    )
    if check:
        subprocess.run([output, "--test-threads=1"], check=True)
        return
    inputs = {original}
    for dep in (deps, target / "release/libarbolearn.d"):
        for word in dep.read_text().splitlines()[0].split(": ", 1)[1].split():
            if Path(word) != shared:
                inputs.add(Path(word).resolve())
    paths = sorted(p.relative_to(ROOT).as_posix() for p in inputs)
    (work / "rust.txt").write_text("".join(f"{p}\n" for p in paths))
    files = [("slice", output), *((p, ROOT / p) for p in paths)]
    (work / "compiled.sha256").write_text(
        "".join(
            f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {name}\n"
            for name, file in files
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--portable", action="store_true")
    args = parser.parse_args()
    build(args.work.resolve(), args.check, args.portable)
