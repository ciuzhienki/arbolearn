# usage: python3 -BS run.py DIRECTORY
"""Build the public example against ordinary Burn libraries in the current checkout."""

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path

from review import HERE, ROOT, check

USAGE = "python3 -BS run.py DIRECTORY"


def build(directory, fast):
    """Keep generated files outside the library tree. Use only the public API."""
    mode = "fast" if fast else "default"
    binary = directory / mode
    flags = []
    config = []
    if fast:
        flags = ["--features", "cpu-fast,mlp-plan"]
        config = ["--cfg", 'feature="mlp-plan"', "--cfg", 'feature="cpu-fast"']
    command = [
        "cargo",
        "build",
        "--locked",
        "--offline",
        "--release",
        "--lib",
        "--manifest-path",
        "crates/burn/Cargo.toml",
        "--message-format=json-render-diagnostics",
        *flags,
    ]
    result = subprocess.check_output(command, cwd=ROOT)
    paths = set()
    libraries = {}
    for entry in map(json.loads, result.splitlines()):
        if entry["reason"] != "compiler-artifact":
            continue
        for name in map(Path, entry["filenames"]):
            if name.suffix in (".rlib", ".so", ".dylib"):
                paths.add(name.parent)
            key = entry["target"]["name"]
            if name.suffix == ".rlib" and key in ("arbolearn", "arbolearn_burn"):
                libraries[key] = name
    if set(libraries) != {"arbolearn", "arbolearn_burn"}:
        raise ValueError("missing public libraries")
    args = ["rustc", "--edition=2024", "-O", *config]
    for path in sorted(paths):
        args.extend(["-L", f"dependency={path}"])
    for key, path in libraries.items():
        args.extend(["--extern", f"{key}={path}"])
    subprocess.run([*args, HERE / "probe.rs", "-o", binary], check=True)
    record = subprocess.check_output([binary])
    check(record.decode("ascii"), fast)
    path = directory / "records" / f"{platform.machine()}-{mode}.tsv"
    with path.open("xb") as stream:
        stream.write(record)
    print(record.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    folder = cli.parse_args().directory.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "records").mkdir()
    os.environ.setdefault("CARGO_TARGET_DIR", str(folder / "build"))
    os.environ.setdefault("CARGO_BUILD_JOBS", "2")
    os.environ.update(
        CARGO_NET_OFFLINE="true", CARGO_INCREMENTAL="0", RAYON_NUM_THREADS="1"
    )
    build(folder, False)
    build(folder, True)
