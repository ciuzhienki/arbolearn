# usage: python3 -BS run.py DIRECTORY
"""Build against locked CPU libraries and record four panels in a new directory."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
USAGE = "python3 -BS run.py DIRECTORY"
PANELS = "DVAB"
ARCHES = ("aarch64", "x86_64")


def groups():
    inputs = [line.split() for line in (HERE / "seeds.txt").read_text().splitlines()]
    expected = ["D", "V", *(["A"] * 16), *(["B"] * 16)]
    if [p for p, _ in inputs] != expected:
        raise ValueError("incomplete panels")
    words = [int(x) for _, x in inputs]
    if len(set(words)) != 34 or not all(0 <= x < 2**64 for x in words):
        raise ValueError("invalid or repeated seed")
    return {key: [s for p, s in inputs if p == key] for key in PANELS}


def build(directory):
    command = [
        "cargo",
        "build",
        "--locked",
        "--offline",
        "--release",
        "--example",
        "average",
        "--manifest-path",
        "crates/burn/Cargo.toml",
        "--message-format=json-render-diagnostics",
    ]
    paths = set()
    libraries = {}
    required = {"arbolearn", "arbolearn_envs", "arbolearn_burn", "serde", "serde_json"}
    for entry in map(
        json.loads, subprocess.check_output(command, cwd=ROOT).splitlines()
    ):
        if entry["reason"] != "compiler-artifact":
            continue
        for name in map(Path, entry["filenames"]):
            if name.suffix in (".rlib", ".so", ".dylib"):
                paths.add(name.parent)
            key = entry["target"]["name"]
            if name.suffix == ".rlib" and key in required:
                libraries[key] = name
    if set(libraries) != required:
        raise ValueError("missing libraries")
    args = ["rustc", "--edition=2024", "-O"]
    for path in sorted(paths):
        args.extend(["-L", f"dependency={path}"])
    for key, path in libraries.items():
        args.extend(["--extern", f"{key}={path}"])
    binary = directory / "probe"
    subprocess.run([*args, HERE / "probe.rs", "-o", binary], check=True)
    return binary


def collect(binary, panel, seeds, environment):
    """Measure a separate worker, including startup and host output."""
    import resource
    import time

    def cpu():
        r = resource.getrusage(resource.RUSAGE_CHILDREN)
        return round((r.ru_utime + r.ru_stime) * 1e9)

    digest = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    arch = platform.machine()
    start = cpu()
    now = time.monotonic_ns()
    worker = subprocess.run(
        [binary, *seeds], check=False, env=environment, capture_output=True, timeout=180
    )
    elapsed = time.monotonic_ns() - now
    used = cpu() - start
    first = f"P {arch} {panel} {elapsed} {used} {digest}\n".encode()
    return worker.returncode, first + worker.stdout + worker.stderr


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    folder = cli.parse_args().directory.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "records").mkdir()
    arch = platform.machine()
    if arch not in ARCHES:
        raise ValueError("use a registered Linux processor")
    os.environ.setdefault("CARGO_TARGET_DIR", str(folder / "build"))
    os.environ.setdefault("CARGO_BUILD_JOBS", "2")
    os.environ.update(
        CARGO_NET_OFFLINE="true", CARGO_INCREMENTAL="0", RAYON_NUM_THREADS="1"
    )
    program = build(folder)
    for phase, seeds in groups().items():
        status, data = collect(program, phase, seeds, os.environ)
        with (folder / "records" / f"{arch}-{phase}.txt").open("xb") as stream:
            stream.write(data)
        if status or data.count(b"\nS ") != 4 * len(seeds):
            raise RuntimeError(f"failed panel {phase}")
        print(f"wrote {arch} panel {phase}")
