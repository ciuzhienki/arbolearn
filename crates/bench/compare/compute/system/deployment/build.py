# usage: python3 -BS build.py DIRECTORY [--discover] [--lint]
"""Build the CPU probe against the public dependencies of the averaging example."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(folder, discover, lint):
    folder.mkdir(parents=True, exist_ok=False)
    env = os.environ | {"CARGO_NET_OFFLINE": "true", "CARGO_INCREMENTAL": "0"}
    env.setdefault("CARGO_TARGET_DIR", str(folder / "target"))
    args = (
        "cargo build --manifest-path crates/burn/Cargo.toml --example average "
        "--release --locked --offline --message-format=json-render-diagnostics"
    )
    output = subprocess.check_output(args.split(), cwd=ROOT, env=env)
    rows = list(map(json.loads, output.splitlines()))
    helpers = runpy.run_path(str(HERE.parents[1] / "history/lag/build.py"))
    inputs = helpers["inventory"](rows, folder)
    paths = {ROOT / row.split("  ", 1)[1] for row in inputs.splitlines()}
    paths.add(ROOT / "crates/burn/examples/average.rs")
    inventory = helpers["manifest"](paths)
    (folder / "rust.sha256").write_text(inventory)
    if not discover and inventory != (HERE / "rust.sha256").read_text():
        raise ValueError("unexpected build inputs")

    libraries, links = {}, set()
    for row in rows:
        if row["reason"] != "compiler-artifact":
            continue
        for file in map(Path, row["filenames"]):
            if file.suffix in {".rlib", ".so", ".dylib"}:
                links.add(file.parent)
            if file.suffix == ".rlib":
                libraries[row["target"]["name"]] = file
    command = ["--edition=2024", "-Copt-level=3", "-Dwarnings", HERE / "worker.rs"]
    for path in sorted(links):
        command.extend(["-L", f"dependency={path}"])
    for name in ("arbolearn", "arbolearn_burn"):
        command.extend(["--extern", f"{name}={libraries[name]}"])
    if lint:
        subprocess.run(
            [
                "clippy-driver",
                *command,
                "--emit=metadata",
                "-o",
                folder / "probe.rmeta",
            ],
            check=True,
            env=env,
        )
    subprocess.run(["rustc", *command, "-o", folder / "worker"], check=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--lint", action="store_true")
    options = parser.parse_args()
    build(options.directory.resolve(), options.discover, options.lint)
