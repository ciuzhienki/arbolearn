# usage: python3 -BS build_additive.py DIRECTORY [--discover]
"""Build a temporary example with the ordinary public CPU learner."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "lag"))
import build

ORIGINALS = {
    "main.rs": HERE / "main.rs",
    "models.rs": HERE.parent / "duel/models.rs",
    "route.rs": HERE / "route.rs",
    "running.rs": HERE.parent / "triangle" / "running.rs",
    "common.rs": HERE.parent / "task.rs",
}


def stage(folder):
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copytree(build.BURN / "src", folder / "src")
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(build.BURN / name, folder / name)
    manifest = folder / "Cargo.toml"
    for path in ("../..", "../device", "../envs", "../validation"):
        replacement = os.path.relpath((build.BURN / path).resolve(), folder)
        if any(c in replacement for c in '"\\\n'):
            raise ValueError("unsupported workspace path")
        build.change(
            manifest,
            f'path = "{path}"',
            f'path = "{replacement}"',
            2 if path == "../device" else 1,
        )
    with manifest.open("a") as f:
        f.write('\n[[example]]\nname = "additive"\npath = "additive/main.rs"\n')
    example = folder / "additive"
    example.mkdir()
    for name, source in ORIGINALS.items():
        shutil.copyfile(source, example / name)


def compile_cpu(folder, discover):
    stage(folder)
    command = [
        "cargo",
        "build",
        "--manifest-path",
        folder / "Cargo.toml",
        "--example",
        "additive",
        "--release",
        "--locked",
        "--offline",
        "--message-format=json-render-diagnostics",
    ]
    env = os.environ | {
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_RELEASE_DEBUG": "0",
        "CARGO_NET_OFFLINE": "true",
    }
    result = subprocess.check_output(command, env=env)
    rows = list(map(json.loads, result.splitlines()))
    [exe] = [
        Path(row["executable"])
        for row in rows
        if row.get("executable") and row["target"]["name"] == "additive"
    ]
    shutil.copy2(exe, folder / "worker")
    sources = {
        build.ROOT / row.split("  ", 1)[1]
        for row in build.inventory(rows, folder).splitlines()
    }
    sources.update({HERE / "build_additive.py", Path(build.__file__).resolve()})
    sources.update(ORIGINALS.values())
    inventory = build.manifest(sources)
    (folder / "inputs.sha256").write_text(inventory)
    if not discover and inventory != (HERE / "rust.sha256").read_text():
        raise ValueError("different compiler inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()
    compile_cpu(args.directory.resolve(), args.discover)
