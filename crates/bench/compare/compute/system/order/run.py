# usage: python3 -BS run.py [--plan]
"""Link the arithmetic check to the locked public Burn crate as in system/public."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def build(plan):
    command = [
        "cargo",
        "test",
        "--locked",
        "--offline",
        "--release",
        "--example",
        "average",
        "--no-run",
        "--manifest-path",
        "crates/burn/Cargo.toml",
        "--message-format=json-render-diagnostics",
    ]
    compiler = ["rustc", "--edition=2024", "-O"]
    if plan:
        command.extend(["--features", "cpu-fast,mlp-plan"])
        compiler.extend(["--cfg", 'feature="cpu-fast"'])
    directories = set()
    crates = {"arbolearn": set(), "arbolearn_burn": set()}
    output = subprocess.check_output(command, cwd=ROOT)
    for entry in map(json.loads, output.splitlines()):
        if entry["reason"] == "compiler-artifact":
            name = entry["target"]["name"]
            for file in map(Path, entry["filenames"]):
                if file.suffix in (".rlib", ".so", ".dylib", ".dll"):
                    directories.add(file.parent)
                if file.suffix == ".rlib" and name in crates:
                    crates[name].add(file)
    for path in sorted(directories):
        compiler.extend(["-L", f"dependency={path}"])
    for key, choices in crates.items():
        if len(choices) != 1:
            raise ValueError(f"expected one library for {key}, found {len(choices)}")
        (library,) = choices
        compiler.extend(["--extern", f"{key}={library}"])
    scratch = ROOT / "archives" / "lab"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="order-", dir=scratch) as directory:
        binary = Path(directory) / ("probe.exe" if os.name == "nt" else "probe")
        subprocess.run(
            [*compiler, HERE / "probe.rs", "-o", binary], cwd=ROOT, check=True
        )
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", action="store_true", help="include the optional CPU plan"
    )
    os.environ.update(
        CARGO_NET_OFFLINE="true", CARGO_INCREMENTAL="0", RAYON_NUM_THREADS="1"
    )
    build(parser.parse_args().plan)
