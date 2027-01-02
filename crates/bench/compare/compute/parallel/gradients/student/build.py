"""Reuse the existing CPU Burn build and identify the project files Cargo read."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
BASE = HERE.parents[2]


def build(folder):
    folder.mkdir(parents=True)
    cmd = "cargo build --manifest-path crates/burn/Cargo.toml --example average --release --locked --offline --message-format=json-render-diagnostics"
    output = subprocess.check_output(
        cmd.split(), cwd=ROOT, env=os.environ | {"CARGO_INCREMENTAL": "0"}
    )
    rows = list(map(json.loads, output.splitlines()))
    helpers = runpy.run_path(str(BASE / "history/lag/build.py"))
    inputs = helpers["inventory"](rows, folder)
    paths = {ROOT / line.split("  ", 1)[1] for line in inputs.splitlines()}
    paths.add(ROOT / "crates/burn/examples/average.rs")
    inventory = helpers["manifest"](paths)
    (folder / "rust.sha256").write_text(inventory)
    artifacts = [
        (r["target"]["name"], p)
        for r in rows
        if r["reason"] == "compiler-artifact"
        for p in map(Path, r["filenames"])
        if p.suffix in {".rlib", ".so", ".dylib"}
    ]
    libs = dict(artifacts)
    args = ["--edition=2024", "-Copt-level=3", "-Dwarnings", HERE / "train.rs"]
    for path in sorted({p.parent for _, p in artifacts}):
        args.extend(["-L", f"dependency={path}"])
    for name in ("arbolearn", "arbolearn_burn", "serde_json"):
        args.extend(["--extern", f"{name}={libs[name]}"])
    args.extend(
        [
            "--remap-path-prefix",
            f"{ROOT}=workspace",
            "--remap-path-prefix",
            f"{Path.home()}=local",
        ]
    )
    subprocess.run(
        ["rustc", *args, "-Cstrip=symbols", "-o", folder / "train"], check=True
    )
    print("source", hashlib.sha256(inventory.encode()).hexdigest())
    print("binary", hashlib.sha256((folder / "train").read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    build(cli.parse_args().directory.resolve())
