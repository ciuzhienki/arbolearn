"""Compile two versions of the search with one shared, deterministic native probe."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUOTA = Path("src/search/_root/_quota.rs")
INPUTS = "9883022a9969fede85da43fbefb22bae75afd91cedc0e1ce9f583c804b768d98"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(root, scratch):
    inventory = HERE / "inputs.sha256"
    if sha(inventory) != INPUTS:
        raise ValueError("changed reference inventory")
    for line in inventory.read_text().splitlines():
        digest, name = line.split("  ", 1)
        original = root / name
        if original.resolve() != original or sha(original) != digest:
            raise ValueError(f"changed library file {name}")
        copy = scratch / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, copy)
        if sha(copy) != digest:
            raise ValueError(f"source changed during copy: {name}")


def compile_pair(root, work):
    work.mkdir()
    compiler = ["rustc", "--edition=2024", "-C", "opt-level=3"]
    features = ["default", "learning", "rl", "search"]
    flags = [arg for f in features for arg in ("--cfg", f'feature="{f}"')]
    externs = []
    with tempfile.TemporaryDirectory(dir=work) as folder:
        scratch = Path(folder)
        source(root, scratch)
        for name in ("control", "proposal"):
            if name == "proposal":
                subprocess.run(
                    [
                        "patch",
                        "--batch",
                        "--forward",
                        "--fuzz=0",
                        "-p1",
                        "-i",
                        HERE / "candidate.patch",
                        QUOTA,
                    ],
                    cwd=scratch,
                    check=True,
                )
            print(name, sha(scratch / QUOTA), flush=True)
            out = work / f"lib{name}.rlib"
            subprocess.run(
                [
                    *compiler,
                    "--crate-name",
                    "arbolearn",
                    "--crate-type",
                    "rlib",
                    "-C",
                    "metadata=" + name,
                    *flags,
                    "src/lib.rs",
                    "-o",
                    out,
                ],
                cwd=scratch,
                check=True,
            )
            externs.extend(["--extern", f"{name}={out}"])
    binary = work / "probe"
    subprocess.run(
        [*compiler, "probe.rs", *externs, "-o", binary], cwd=HERE, check=True
    )
    print("probe", sha(binary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path.cwd(), type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("RUSTC_WRAPPER"):
        parser.error("use the native compiler without a wrapper")
    compile_pair(args.root.resolve(), args.work.absolute())
