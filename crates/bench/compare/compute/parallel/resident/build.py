"""Reuse the locked endplay CUDA build and link one private resident service."""

import argparse
import json
import runpy
import subprocess
from pathlib import Path

import study

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
LIBS = ["arbolearn", "arbolearn_burn", "arbolearn_device", "cubecl", "serde_json"]


def libraries(data):
    libs = {}
    for row in map(json.loads, data.splitlines()):
        if row["reason"] == "compiler-artifact":
            name = row["target"]["name"]
            # Ignore the host build script copies of the JSON library.
            if name in LIBS and row["profile"]["opt_level"] == "3":
                for item in map(Path, row["filenames"]):
                    if item.suffix != ".rlib":
                        continue
                    if not item.is_file() or libs.setdefault(name, item) != item:
                        raise ValueError(f"missing or ambiguous artifact for {name}")
    return [arg for name in LIBS for arg in ("--extern", f"{name}={libs[name]}")]


def build(work, check):
    work = work.resolve()
    work.mkdir(parents=True)
    before = study.build_sources(), study.library()
    network = runpy.run_path(str(HERE.parent / "endplay/build.py"))["network"]
    paths = network(work, True)
    args = [
        "--edition=2024",
        "-Copt-level=3",
        "-Ccodegen-units=16",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
        "--crate-name=resident_compare",
        "--cfg",
        'feature="cuda"',
        *paths[: paths.index("--extern")],
        *libraries((work / "build.jsonl").read_bytes()),
        HERE / "worker.rs",
    ]
    if check:
        subprocess.run(
            ["clippy-driver", *args, "--test", "--emit=metadata", "--out-dir", work],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(["rustc", *args, "--test", "-o", work / "unit"], check=True)
        subprocess.run([work / "unit", "--test-threads=1"], check=True)
    subprocess.run(["rustc", *args, "-o", work / "worker"], check=True)
    after = study.build_sources(), study.library()
    if before != after:
        raise ValueError("build inputs changed")
    study.save(
        work / "receipt.json",
        {
            "sources": after[0],
            "library": after[1],
            "worker": study.sha(work / "worker"),
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    build(options.work, options.check)
