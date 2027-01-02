"""Compile the previous and local repair paths into one disposable CUDA binary."""

import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CATALOG = ROOT / "crates/bench/measurements"
PATCH = CATALOG / "propagation.patch"
DEVICE = Path("crates/device/src")
KERNELS = DEVICE / "returns/kernels.rs"
CUDA = DEVICE / "cuda/returns.rs"
BASE = "5be3d21d36c65b8627fa550955dd57ee665c7eabfde580dd6a0e21286b2779bf"
BEFORE = "a5fe99b204bb563c7227774d6666d412396380f493abb0a5d43d8daf64e58623"
AFTER = "9d2aef3b2f4c97cf2b23416fd75aa2c5e19ed440efe359ac03356f4a3fe964a8"
CHANGE = "d3c740e0c6f1531a698d1dec3c8eee063c4ac9289338e291763c719230a2efc0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def signature(directory, names):
    lines = "".join(
        f"{sha((directory / p).read_bytes())}  {p}\n" for p in sorted(names, key=str)
    )
    return sha(lines.encode())


def inputs():
    files = {Path("Cargo.lock"), Path("crates/device/Cargo.lock")}
    for package in (
        ".",
        "crates/bench" if (ROOT / "crates/bench").is_dir() else "bench",
        "crates/validation",
        "crates/device",
        "crates/envs",
    ):
        base = Path(package)
        files.add(base / "Cargo.toml")
        files.update(p.relative_to(ROOT) for p in (ROOT / base / "src").rglob("*.rs"))
    return files


def stage(tree):
    """Accept either complete revision. Only patch files inside the new directory."""
    patch = PATCH.read_bytes()
    require(sha(patch) == CHANGE, "modified propagation patch")
    inventory = (CATALOG / "propagation-code.sha256").read_bytes()
    require(sha(inventory) == AFTER, "modified revision inventory")
    changed = [Path(line[66:]) for line in inventory.decode().splitlines()]
    files = inputs()
    tree.mkdir(parents=True)
    for path in sorted(files):
        read = ROOT / path
        require(read.is_file() and not read.is_symlink(), f"missing source {path}")
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(read, tree / path)

    def apply(*options):
        subprocess.run(
            ["git", "apply", *options, "-"],
            cwd=tree,
            input=patch,
            check=True,
            env={
                "PATH": os.environ.get("PATH", os.defpath),
                "GIT_CEILING_DIRECTORIES": str(tree.resolve().parent),
            },
        )

    if signature(tree, changed) == AFTER:
        apply("--reverse")
    require(signature(tree, changed) == BEFORE, "mixed kernel revisions")
    require(signature(tree, files) == BASE, "use the measured source export")
    old = (tree / KERNELS).read_text()
    host = (tree / CUDA).read_text()
    apply()
    require(signature(tree, changed) == AFTER, "could not reconstruct local repair")

    # Share prediction and verification. Only the repair kernel differs.
    previous = old[old.index("// A separate launch orders all marker") :]
    with (tree / KERNELS).open("a") as out:
        out.write("\npub(crate) mod prior {\nuse super::*;\n" + previous + "\n}\n")
    # Dispatch, width policy, cache and launch arguments come from the old source.
    evaluate = host[host.index("    fn evaluate<") : host.index("    fn sweep<")]
    verify = host[
        host.index("    fn verify<") : host.index("    pub(super) fn read_lookup")
    ]
    functions = (evaluate + verify).replace("fn evaluate<", "fn earlier<")
    for name in ("verify", "verify_group", "verify_horizon"):
        functions = functions.replace(f"fn {name}<", f"fn earlier_{name}<").replace(
            f"self.{name}::", f"self.earlier_{name}::"
        )
    functions = functions.replace("kernels::repair::", "kernels::prior::repair::")
    with (tree / CUDA).open("a") as out:
        out.write("\nimpl CudaTraceBatch {\n" + functions + "\n}\n")
        out.write("mod experiment;\npub use experiment::run;\n")
    with (tree / DEVICE / "cuda.rs").open("a") as out:
        out.write("\npub use returns::run;\n")
    dest = tree / DEVICE / "cuda/returns"
    for module in ("experiment", "measure", "work"):
        target = dest if module == "experiment" else dest / "experiment"
        target.mkdir(exist_ok=True)
        shutil.copyfile(HERE / f"driver/{module}.rs", target / f"{module}.rs")
    binary = tree / DEVICE / "bin/propagation.rs"
    binary.parent.mkdir(exist_ok=True)
    binary.write_text("fn main() { arbolearn_device::cuda::run().unwrap(); }\n")


def build(work, stage_only):
    tree = work / "tree"
    stage(tree)
    if stage_only:
        return
    target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target")).resolve()
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--features",
            "cuda",
            "--manifest-path",
            str(tree / "crates/device/Cargo.toml"),
            "--bin",
            "propagation",
            "--target-dir",
            str(target),
        ],
        check=True,
    )
    result = work / "propagation"
    with (target / "release/propagation").open("rb") as src, result.open("xb") as out:
        shutil.copyfileobj(src, out)
    result.chmod(0o755)
    print(sha(result.read_bytes()), result.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    build(args.work.resolve(), args.stage_only)
