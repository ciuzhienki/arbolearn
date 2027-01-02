# usage: python3 -BS build.py DIRECTORY
"""Build a private copy of the CPU example with an additional test module."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BURN = ROOT / "crates/burn"
AVERAGE = HERE.parent / "history/average.rs"


def fingerprint():
    paths = {AVERAGE, BURN / "Cargo.lock", HERE / "build.py"}
    paths.update(HERE.glob("*.rs"))
    paths.update((BURN / "bench").rglob("*"))
    for crate in (
        ROOT,
        BURN,
        ROOT / "crates/device",
        ROOT / "crates/envs",
        ROOT / "crates/validation",
    ):
        paths.add(crate / "Cargo.toml")
        paths.update((crate / "src").rglob("*"))
    lines = []
    for path in sorted(paths):
        if path.is_symlink():
            raise ValueError(f"unexpected source link at {path.name}")
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(ROOT)}\n")
    return "".join(lines).encode()


def stage(directory):
    manifest = (BURN / "Cargo.toml").read_text()
    for old in ("../..", "../device", "../envs", "../validation"):
        new = os.path.relpath((BURN / old).resolve(), directory)
        if any(char in new for char in ('"', "\\", "\n")):
            raise ValueError("unsupported directory name")
        if manifest.count(f'path = "{old}"') != (2 if old == "../device" else 1):
            raise ValueError(f"unexpected manifest dependency {old}")
        manifest = manifest.replace(f'path = "{old}"', f'path = "{new}"')
    manifest += '\n[[example]]\nname = "q_stream"\npath = "bench/q_stream.rs"\n'

    directory.mkdir(parents=True, exist_ok=False)
    (directory / "Cargo.toml").write_text(manifest)
    shutil.copyfile(BURN / "Cargo.lock", directory / "Cargo.lock")
    for name in ("src", "examples", "bench"):
        shutil.copytree(BURN / name, directory / name)
    example = directory / "bench/q_stream.rs"
    shutil.copyfile(BURN / "bench/q_control.rs", example)
    with example.open("a") as out:
        out.write('\n#[cfg(test)]\n#[path = "stream/mod.rs"]\nmod stream;\n')
    base = directory / "bench/stream"
    base.mkdir()
    for source in (AVERAGE, *HERE.glob("*.rs")):
        shutil.copyfile(source, base / source.name)


def build(directory):
    inputs = fingerprint()
    stage(directory)
    command = [
        "cargo",
        "test",
        "--release",
        "--offline",
        "--locked",
        "--manifest-path",
        directory / "Cargo.toml",
        "--example",
        "q_stream",
        "--features",
        "cpu-fast,mlp-plan",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    artifacts = subprocess.check_output(command).splitlines()
    [worker] = [
        Path(item["executable"])
        for item in map(json.loads, artifacts)
        if item.get("executable") and item["target"]["name"] == "q_stream"
    ]
    if inputs != fingerprint():
        raise ValueError("inputs changed during compilation")
    (directory / "inputs.sha256").write_bytes(inputs)
    shutil.copy2(worker, directory / "worker")
    print(f"{hashlib.sha256(inputs).hexdigest()}  inputs.sha256")
    print(f"{hashlib.sha256(worker.read_bytes()).hexdigest()}  worker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, usage="python3 -BS build.py DIRECTORY"
    )
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory.resolve())
