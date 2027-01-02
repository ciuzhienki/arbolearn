"""Build the same staged comparison for the CUDA 12.8 Ubuntu runner."""

import argparse
import importlib.util
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOST = "x86_64-unknown-linux-gnu"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect(binary):
    data = binary.read_bytes()
    if any(str(path).encode() in data for path in (Path.home(), HERE.parents[6])):
        raise ValueError("local path in portable binary")
    tags = subprocess.check_output(["readelf", "-W", "-V", str(binary)], text=True)
    versions = re.findall(r"Name: GLIBC_([0-9.]+)\s+Flags:", tags)
    if not versions or max(tuple(map(int, v.split("."))) for v in versions) > (2, 39):
        raise ValueError("incompatible glibc link")
    dynamic = subprocess.check_output(["readelf", "-d", str(binary)], text=True)
    if "RPATH" in dynamic or "RUNPATH" in dynamic:
        raise ValueError("unexpected search path")
    return data


def build(work):
    source = load("study", HERE.parent / "build.py")
    waves = load("waves", HERE.parents[1] / "waves/build.py")
    tree = work / "tree"
    source.stage(tree)
    waves.ROOT = tree
    waves.DEVICE = tree / "crates/device"
    target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target")).resolve()
    sysroot = subprocess.check_output(["rustc", "--print=sysroot"], text=True).strip()
    roots = (
        (Path.home(), "/build"),
        (os.environ.get("CARGO_HOME", Path.home() / ".cargo"), "/cargo"),
        (sysroot, "/rust"),
        (source.ROOT, "/workspace"),
        (target.parent if target.name == "target" else target, "/build/kernel"),
    )
    flags = [f"--remap-path-prefix={p}={alias}" for p, alias in roots]
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_NET_OFFLINE="true",
        CARGO_INCREMENTAL="0",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags),
    )
    waves.configure_cuda(env, HOST)
    binary = work / "propagation"
    source.require(not binary.exists(), "choose an empty work directory")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        compat = waves.glibc_flags(target, Path(tmp), HOST, "2.39")
        deps = waves.libraries(env, HOST, True)
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "--target",
                HOST,
                "-Copt-level=3",
                "-Ccodegen-units=16",
                "-Cstrip=symbols",
                *flags,
                *compat,
                *deps,
                waves.DEVICE / "src/bin/propagation.rs",
                "-o",
                binary,
            ],
            env=env,
            cwd=tree,
            check=True,
        )
    print(source.sha(inspect(binary)), binary.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    build(parser.parse_args().work.resolve())
