# usage: python3 -BS build.py DIRECTORY [--discover] [--lint]
"""Link a CPU measurement against the checked dependency graph of the Burn example."""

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
    command = (
        "cargo build --manifest-path crates/burn/Cargo.toml --example average "
        "--release --locked --offline --message-format=json-render-diagnostics"
    )
    rows = list(
        map(
            json.loads,
            subprocess.check_output(command.split(), cwd=ROOT, env=env).splitlines(),
        )
    )
    helpers = runpy.run_path(str(HERE.parent / "lag/build.py"))
    inputs = helpers["inventory"](rows, folder)
    paths = {ROOT / row.split("  ", 1)[1] for row in inputs.splitlines()}
    paths.add(ROOT / "crates/burn/examples/average.rs")
    inventory = helpers["manifest"](paths)
    (folder / "rust.sha256").write_text(inventory)
    if not discover and inventory != (HERE / "rust.sha256").read_text():
        raise ValueError("unexpected build inputs")

    artifacts = [
        (row["target"]["name"], path)
        for row in rows
        if row["reason"] == "compiler-artifact"
        for path in map(Path, row["filenames"])
        if path.suffix in {".rlib", ".so", ".dylib"}
    ]
    args = ["--edition=2024", "-Copt-level=3", "-Dwarnings", HERE / "worker.rs"]
    libraries = dict(artifacts)
    for path in sorted({p.parent for _, p in artifacts}):
        args.extend(["-L", f"dependency={path}"])
    for name in ("arbolearn", "arbolearn_burn", "serde_json", "burn_pack"):
        args.extend(["--extern", f"{name}={libraries[name]}"])
    args.extend(
        [
            "--remap-path-prefix",
            f"{ROOT}=workspace",
            "--remap-path-prefix",
            f"{Path.home()}=local",
        ]
    )
    if lint:
        subprocess.run(
            ["clippy-driver", *args, "--emit=metadata", "-o", folder / "lint.rmeta"],
            check=True,
            env=env,
        )
    subprocess.run(
        ["rustc", *args, "-Cstrip=symbols", "-o", folder / "worker"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--lint", action="store_true")
    options = parser.parse_args()
    build(options.directory.resolve(), options.discover, options.lint)
