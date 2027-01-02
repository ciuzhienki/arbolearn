"""Recover the previous synchronous solver only inside an independent scratch tree."""
# usage: python3 -BS prior.py DEST

import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
PATCH = "d669cdb6e867193f36647368f51bb8e80ef6a54f19375c407018aa0898dbaee6"
INDEX = "421fd8e4a91e04932874b0e207da4cb96b7d882766832b585a973b41f478e3d0"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entries():
    path = HERE / "versions.sha256"
    if sha(path) != INDEX:
        raise ValueError("changed solver manifest")
    for line in path.read_text().splitlines():
        pair, name = line.split("  ")
        old, new = pair.split()
        yield Path(name), old, new


def restore(copy):
    copy = copy.resolve()
    before = True
    after = True
    added = []
    if copy == ROOT:
        raise ValueError("need a separate scratch tree")
    for name, old, new in entries():
        path = copy / name
        if path.resolve() != path or (
            path.exists() and (ROOT / name).exists() and path.samefile(ROOT / name)
        ):
            raise ValueError(f"linked source {name}")
        found = sha(path) if path.is_file() else "-"
        before &= found == old
        after &= found == new
        if old == "-":
            added.append(name)
    if before:
        return added
    patch = HERE / "implementation.patch"
    if not after or sha(patch) != PATCH:
        raise ValueError("unknown solver sources or patch")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(copy.parent)
    subprocess.run(
        ["git", "apply", "--reverse", "--whitespace=error-all", patch],
        cwd=copy,
        env=env,
        check=True,
    )
    # Each added file was fingerprinted above. Archives count even unreferenced modules.
    for name in added:
        (copy / name).unlink()
    for name, old, _ in entries():
        if old != "-" and sha(copy / name) != old:
            raise ValueError(f"incorrect recovered file {name}")
    return added


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    args.destination.mkdir(parents=True)
    shutil.copytree(ROOT / "src", args.destination / "src")
    restore(args.destination)
