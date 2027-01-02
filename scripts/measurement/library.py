"""Export the immutable single-crate sources used by the post-move collectors."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .catalog import CATALOG, DIGEST, current, regular, relative, require
from .history import HISTORY, record
from .samples import read_group
from .shared import archive

LISTING = current(CATALOG) / "pre-split.sha256"
SOLVER = current(CATALOG) / "mdp-screening.sha256"
MEMBER = HISTORY / "pre-split.json"
NEW = (
    Path("crates/mdp"),
    Path("crates/numerics"),
    Path("crates/sampling"),
    Path("research/jax"),
)


def inputs(read):
    """Reuse the solver's complete Rust inventory. Pin only the extra inputs here."""
    names = {}
    for listing in (SOLVER, LISTING):
        for row in read(listing).decode().splitlines():
            value, name = row.split("  ", 1)
            path = relative(name)
            if listing == SOLVER and path.parts[0] != "src":
                continue
            require(
                path not in names and DIGEST.fullmatch(value),
                f"invalid pre-split source {name}",
            )
            names[path] = value
    require(Path("src/lib.rs") in names, "missing pre-split library")
    return names


def verify(names, files):
    require(names.keys() == files.keys(), "incomplete pre-split snapshot")
    for path, checksum in names.items():
        require(
            hashlib.sha256(files[path]).hexdigest() == checksum,
            f"wrong pre-split source {path}",
        )


def validated(root, document):
    """Use the same source list for replay and for the older patch recipes."""
    names = inputs(lambda p: regular(root / p).read_bytes())
    files = {relative(name): text.encode() for name, text in document.items()}
    verify(names, files)
    return files


def prepare(root, paths):
    """Remove later crates from a copy plan. Leave the live checkout untouched."""
    files = validated(root, record(root, MEMBER))
    keep = {
        p
        for p in paths
        if p != LISTING
        and p not in files
        and p.parts[0] != "src"
        and not any(p.is_relative_to(new) for new in NEW)
    }
    return keep, files


def write(root, target, files, *, keep_tests):
    """Create only new files in the disposable export, never replace a link."""
    require(root.resolve() != target.resolve(), "need a disposable library copy")
    for name, data in files.items():
        path = target / relative(str(name))
        require(path.resolve() == path.absolute(), f"unsafe destination {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)
        if name.parts[0] == "scripts":
            shutil.copymode(regular(root / name), path)
    if keep_tests:
        # Point and training workers restore their own earlier game revisions.
        # Only they need the authenticated test group inside the standalone tree.
        tests = read_group(lambda p: regular(root / p).read_bytes())
        source = regular(archive.cached(tests))
        cache = target / "archives/lab/data" / source.name
        require(cache.resolve() == cache.absolute(), "unsafe test cache path")
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("xb") as output, source.open("rb") as stream:
            shutil.copyfileobj(stream, output)


def build(root, snapshot, target):
    """Pack a verified copy of the original source snapshot into the tests group."""
    names = inputs(lambda p: regular(root / p).read_bytes())
    files = {path: regular(snapshot / path).read_bytes() for path in names}
    verify(names, files)
    document = {str(p): files[p].decode() for p in sorted(files)}
    output = target / MEMBER
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("test_inputs", type=Path)
    args = cli.parse_args()
    build(Path(__file__).resolve().parents[2], args.snapshot, args.test_inputs)
