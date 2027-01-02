# usage: build.py --work DIR [--check | --arm]
"""Build the worker from the dependency-free library and the earlier study code."""

import argparse
import hashlib
import os
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
HELPERS = {
    "src/tasks.rs": [("pub fn standardize(", "fn priors(")],
    "switch/main.rs": [("fn mass(", "fn table("), ("fn optimize(", "fn decide(")],
    "precision/main.rs": [
        ("struct Offer {", "struct Forecast {"),
        ("type Table =", "fn protect("),
    ],
    "dependence/main.rs": [
        ("struct Contract<", "struct Input<"),
        ("impl Model<", "fn profile("),
    ],
}
PYTHON = (
    "precision/allocation.py",
    "switch/policy.py",
    "oracle.py",
    "plan.py",
    "measure.py",
    "inference.py",
)
LOCAL = (
    "protocol.md",
    "commitments.json",
    "build.py",
    "main.rs",
    "schedule.rs",
    "verify.py",
    "study.py",
    "analysis.py",
    "review.py",
    "test_increment.py",
)


def inventory(core):
    # Include the conditional x86 winner module used for local replay as well as the Arm collector inputs.
    paths = [
        ROOT / "Cargo.toml",
        ROOT / "src/root/_winner/avx.rs",
        *(ROOT / p for p in core),
    ]
    paths.extend(HERE.parent / name for name in (*HELPERS, *PYTHON))
    paths.extend(HERE / name for name in LOCAL)
    return "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n"
        for path in sorted(set(paths))
    )


def helpers():
    for name, spans in HELPERS.items():
        text = (HERE.parent / name).read_text()
        for start, end in spans:
            i = text.index(start)
            yield text[i : text.index(end, i)]


def build(work, arm=False, check=False, manifest=False):
    work = work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    rust = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["rust-version"]
    planner = work / "helpers.rs"
    planner.write_text("\n".join(helpers()))
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(work / "target"),
        CARGO_PKG_RUST_VERSION=rust,
        INCREMENT_HELPERS=str(planner),
        ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
        ZIG_LOCAL_CACHE_DIR=str(work / "zig-local"),
    )
    flags = [
        "--edition=2024",
        f"--remap-path-prefix={Path.home()}=/build",
        "-O",
        "-Ccodegen-units=1",
        "-Dwarnings",
    ]
    if arm:
        flags += ["--target", "aarch64-unknown-linux-gnu"]
    lib = work / ("arm" if arm else "native")
    lib.mkdir(exist_ok=True)
    core = ["rustc", "--crate-type=rlib", "--crate-name=arbolearn", *flags]
    for feature in ("default", "learning", "rl", "search"):
        core += ["--cfg", f'feature="{feature}"']
    deps = lib / "core.d"
    core += [f"--emit=link,dep-info={deps}", "--out-dir", lib, "src/lib.rs"]
    subprocess.run(core, check=True, cwd=ROOT, env=env)
    paths = deps.read_text().splitlines()[0].split(": ", 1)[1].split()
    if (
        not paths
        or "src/lib.rs" not in paths
        or any(not p.startswith("src/") for p in paths)
    ):
        raise ValueError("unexpected library dependencies")
    source = HERE / "source.sha256"
    if manifest:
        with source.open("x") as stream:
            stream.write(inventory(paths))
    elif source.exists() and source.read_text() != inventory(paths):
        raise ValueError("measured sources changed")
    flags += [
        "--extern",
        f"arbolearn={lib / 'libarbolearn.rlib'}",
        str(HERE / "main.rs"),
    ]
    if arm:
        linker = work / "link"
        linker.write_text(
            '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
        )
        linker.chmod(0o700)
        flags += [f"-Clinker={linker}", "-Clinker-flavor=gcc", "-Cstrip=symbols"]
    output = lib / ("tests" if check else "increment")
    if check:
        flags += ["--test"]
    subprocess.run(
        ["clippy-driver" if check else "rustc", *flags, "-o", output],
        cwd=ROOT,
        env=env,
        check=True,
    )
    if check:
        subprocess.run([output, "--test-threads=1"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    for arg in ("arm", "check", "manifest"):
        modes.add_argument("--" + arg, action="store_true")
    build(**vars(parser.parse_args()))
