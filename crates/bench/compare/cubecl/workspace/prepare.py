"""Check all workspace patches on disposable copies. Building needs --build PATH."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from replay_sources import restore_format, restore_replay, restore_split_layout
from study import ARMS, HERE, ROOT, arm_sources, digest

FEATURES = "profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling,search,cube-dnn"
CARGO = [
    "--release",
    "--manifest-path",
    "burn/Cargo.toml",
    "--locked",
    "--no-default-features",
    "--features",
    FEATURES,
]
WORKER = Path("burn/bench/q_control.rs")
ARCHIVED = "f655f86e030e3e5cbab6182ccd53b55e6a9f8facd2bdeb9a99cd066eae91f944"


def _lock_order(data):
    """Restore Cargo v4 ordering after mapping local package names back."""
    separator = b"\n\n[[package]]\n"
    header, *packages = data.removesuffix(b"\n").split(separator)
    # Keep the version order and bytes of every external package. Only
    # local packages have dependencies on the renamed workspace crates.
    packages.sort(key=lambda block: block.split(b'"', 2)[1])
    for i, block in enumerate(packages):
        if block.startswith(b'name = "mcts'):
            prefix, start, dependencies = block.partition(b"dependencies = [\n")
            if start:
                entries = dependencies.removesuffix(b"]").splitlines(keepends=True)
                packages[i] = prefix + start + b"".join(sorted(entries)) + b"]"
    return separator.join([header, *packages]) + b"\n"


def copy_archived(source, target):
    """Use the original crate names in the disposable A16 source tree."""
    if target.is_symlink() or (target.exists() and source.samefile(target)):
        raise ValueError(f"expected a disposable destination: {target}")
    data = source.read_bytes()
    old = data.replace(b"arbolearn", b"mcts").replace(b"ARBOLEARN_", b"MCTS_")
    if source.name == "Cargo.toml":
        old = old.replace(b"Arbolearn", b"mcts")
    if source.name == "Cargo.lock" and old != data:
        old = _lock_order(old)
    target.write_bytes(old)


def copy_source(work):
    copy_tree(work)
    restore_layout(work)


def copy_tree(work):
    """Copy the historical sources and return any relocated probe templates."""
    for folder in ("", "envs", "validation", "bench", "device", "burn"):
        manifest = Path(folder) / "Cargo.toml"
        (work / manifest).parent.mkdir(exist_ok=True)
        copy_archived(ROOT / manifest, work / manifest)
    for file in ("Cargo.lock", "burn/Cargo.lock", "device/Cargo.lock"):
        copy_archived(ROOT / file, work / file)
    for folder in (
        "src",
        "envs/src",
        "validation/src",
        "validation/examples",
        "bench/src",
        "device/src",
        "device/tests",
        "device/bench",
        "burn/src",
        "burn/bench",
        "burn/examples",
        "burn/tests",
    ):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in (".rs", ".cu", ".h") and path.is_file():
                copy = work / path.relative_to(ROOT)
                copy.parent.mkdir(exist_ok=True, parents=True)
                copy_archived(path, copy)
    if b'name = "arbolearn"' in (ROOT / "Cargo.toml").read_bytes():
        restore_format(work)
    return restore_replay(work)


def restore_layout(work):
    """Restore the inputs of the layout comparisons before any study patches."""
    files = (
        "burn/bench/q_control/joint.rs",
        "burn/bench/q_control/rolling.rs",
        "burn/bench/q_control/rolling/columns.rs",
        "burn/bench/q_control/rolling/inputs.rs",
        "burn/src/_backup.rs",
        "burn/src/_cube/root.rs",
        "burn/src/_network.rs",
        "burn/src/_network/dense.rs",
        "burn/src/_network/dense/prefix_tests.rs",
        "burn/src/_network/dense/project.rs",
        "burn/src/dqn/_batch.rs",
        "burn/src/dqn/_root.rs",
        "burn/src/dqn/_tests/_rules.rs",
    )

    def fingerprint():
        result = hashlib.sha256()
        for name in files:
            path = work / name
            original = ROOT / name
            if path.is_symlink() or (
                path.exists() and original.exists() and path.samefile(original)
            ):
                raise ValueError(f"expected a copied layout source: {name}")
            value = digest(path) if path.exists() else "-"
            result.update(f"{value}  {name}\n".encode())
        return result.hexdigest()

    archived = "b129e5ed23d5a05b7dc5b08c11cb55923a4554dea03ee60e17faa33960f2c441"
    current = fingerprint()
    if current == "2bb9774edb13511ed5e54fa799ab292b24bda2ab49169b82d531a629b1c480ed":
        restore_split_layout(work)
        current = fingerprint()
    if current == archived:
        return
    if current != "cb6178b1415e0888f1b3783bb551befaf3a81411c44d39dc024310cdab5d45b7":
        raise ValueError("unrecognized layout source revision")
    patches = {
        "layout-bench": "e8380ab4a30fcd1a3fc253c4b81d4754efe408a686eaae21ee0a0cbecae67f8e",
        "layout-src": "a13c96412444eb40352da17c968f7fe84a166f576838c236721820f3d95113d5",
    }
    for name, expected in patches.items():
        if digest(HERE / (name + ".patch")) != expected:
            raise ValueError(f"unexpected patch checksum: {name}")
    for name in patches:
        apply(work, name, stdout=sys.stderr)
    if fingerprint() != archived:
        raise ValueError("layout sources differ from the archived inputs")


def apply(work, patch, *, stdout=None):
    subprocess.run(
        [
            "patch",
            "--batch",
            "--forward",
            "--fuzz=0",
            "-p1",
            "-i",
            HERE / (patch + ".patch"),
        ],
        cwd=work,
        check=True,
        stdout=stdout,
    )


def source_hashes(work, arm):
    hashes = {name: digest(work / name) for name in arm_sources(arm)}
    if hashes != arm_sources(arm):
        raise ValueError(f"{arm} does not match the four archived sources")
    return "".join(f"{sha}  {name}\n" for name, sha in hashes.items())


def build(work, out):
    copy_source(work)
    source_hashes(work, "baseline")
    if digest(work / WORKER) != ARCHIVED:
        apply(work, "score")
    if out:
        out.mkdir(parents=True)
        env = os.environ | {
            "CARGO_TARGET_DIR": str(work / "build"),
            "CARGO_INCREMENTAL": "0",
            "MCTS_TEST_CUDA": "1",
            "CUDARC_CUDA_VERSION": "13000",
        }
        common = {
            p.relative_to(work): digest(p)
            for p in sorted(work.rglob("*"))
            if p.is_file()
        }
        for name in ("control.py", "control_jax.py"):
            worker = Path("bench/compare/training", name)
            common[worker] = digest(ROOT / worker)
        (out / "files.txt").write_text(
            "".join(f"{sha}  {path}\n" for path, sha in common.items())
        )

    # Reset every arm to the verified historical bytes, including test switches.
    # Re-reading the checkout here could undo the restoration or pick up edits.
    baseline = {path: (work / path).read_bytes() for path in arm_sources("baseline")}
    binaries = {}
    for arm, label in ARMS.items():
        if arm != "baseline":
            for path, data in baseline.items():
                (work / path).write_bytes(data)
            apply(work, label)
        sources = source_hashes(work, arm)
        print(label, "verified")
        if not out:
            continue
        (work / "burn/src/lib.rs").touch()
        (work / WORKER).touch()
        subprocess.run(
            ["cargo", "build", *CARGO, "--example", "q_control"],
            cwd=work,
            check=True,
            env=env,
        )
        binary = out / ("q-" + arm)
        shutil.copy(work / "build/release/examples/q_control", binary)
        sha = digest(binary)
        if sha in binaries.values():
            raise ValueError("unexpected duplicate executable")
        binaries[binary.name] = sha
        (out / (arm + ".sources.txt")).write_text(sources)
        if arm == "lt-v2":
            for filters in (
                ["_cube::blas", "_capture::workspace", "--nocapture"],
                ["_cube::blas::tests::require_", "--ignored"],
            ):
                subprocess.run(
                    [
                        "cargo",
                        "test",
                        *CARGO,
                        "--lib",
                        "--",
                        *filters,
                        "--test-threads=1",
                    ],
                    cwd=work,
                    env=env,
                    check=True,
                )
    if out:
        (out / "hashes.txt").write_text(
            "".join(f"{sha}  {name}\n" for name, sha in binaries.items())
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", type=Path, help="new directory for four executables and certificates"
    )
    args = parser.parse_args()
    if args.build and args.build.exists():
        parser.error("choose a new output directory")
    with tempfile.TemporaryDirectory(prefix="workspace-") as scratch:
        build(Path(scratch), args.build)
