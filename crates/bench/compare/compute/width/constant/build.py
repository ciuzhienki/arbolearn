"""Compile the two production libraries side by side in a disposable checkout."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import link

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CATALOG = ROOT / "crates/bench/measurements"
PATCH = "3f5eec24ac399fa4875f5d13f8f0e8d4f32a045066a24e0288a039754abc60dd"
NEW = "3098855970ec9951f46603d14457ba5bedd0296d488345984b72f42c13cc6e89"
OLD = "ac05df3784dd2bff27e5cd98d177f7b8061be41ff98aa74d496066af3abfbe65"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def inventory(name):
    rows = (CATALOG / name).read_text().splitlines()
    return {
        Path(k): v for v, k in (r.split("  ", 1) for r in rows) if k.startswith("src/")
    }


def signature(tree, paths):
    rows = "".join(f"{checksum((tree / p).read_bytes())}  {p}\n" for p in sorted(paths))
    return checksum(rows.encode())


def copy_inputs(tree):
    catalog = inventory("compute.sha256")
    catalog.update(inventory("description.sha256"))
    catalog.update(inventory("opening-code.sha256"))
    changed = inventory("constant-code.sha256")
    for p, digest in catalog.items():
        origin = ROOT / p
        if ".." in p.parts or origin.resolve() != origin:
            raise ValueError(f"invalid path {p}")
        data = origin.read_bytes()
        if checksum(data) not in (digest, changed.get(p)):
            raise ValueError(f"unexpected source {p}")
        (tree / p).parent.mkdir(parents=True, exist_ok=True)
        (tree / p).write_bytes(data)
    return changed


def compile_pair(work, target):
    work.mkdir()
    patch = link.checked(HERE / "candidate.patch", PATCH).encode()
    features = ["default", "learning", "rl", "search"]
    flags = [arg for f in features for arg in ("--cfg", f'feature="{f}"')]
    if target:
        flags.extend(["--target", target])
    with tempfile.TemporaryDirectory(dir=work) as folder:
        tree = Path(folder)
        changed = copy_inputs(tree)
        for role, required in (("control", OLD), ("proposal", NEW)):
            if signature(tree, changed) != required:
                subprocess.run(
                    ["git", "apply", *(["-R"] if role == "control" else []), "-"],
                    input=patch,
                    cwd=tree,
                    env={
                        "PATH": os.environ.get("PATH", os.defpath),
                        "GIT_CEILING_DIRECTORIES": str(tree.parent),
                    },
                    check=True,
                )
            if signature(tree, changed) != required:
                raise ValueError(f"wrong library for {role}")
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "--crate-type=rlib",
                    "--crate-name=arbolearn",
                    "-Copt-level=3",
                    "-Cstrip=symbols",
                    f"-Cmetadata={role}",
                    f"--remap-path-prefix={tree}=.",
                    f"--remap-path-prefix={Path.home()}=/build",
                    *flags,
                    "src/lib.rs",
                    "-o",
                    work / f"lib{role}.rlib",
                ],
                check=True,
                cwd=tree,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--target")
    parser.add_argument("--linker", type=Path)
    args = parser.parse_args()
    out = args.work.resolve()
    compile_pair(out, args.target)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        link.link(
            ROOT, out, Path(temp), args.target, args.linker and args.linker.resolve()
        )


if __name__ == "__main__":
    main()
