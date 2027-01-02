"""Recover named historical source blobs without preserving the old Git history."""
# usage: python3 -BS -m scripts.measurement.history TEST_INPUTS

import argparse
import difflib
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

from .catalog import CATALOG, current, parse, regular, relative, require
from .samples import read_group
from .storage import inspect, missing

REFERENCE = "4c31390628e999f719b298463996f9ac24824548"
HISTORY = CATALOG / "history"
RECIPE = HISTORY / f"{REFERENCE}.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def from_tree(root, base, paths):
    """Read only explicitly requested blobs. A missing file differs from a missing tree."""
    names = sorted(paths)
    refs = "".join(f"{base}:{name}\n" for name in names)
    items = io.BytesIO(
        subprocess.check_output(
            ["git", "cat-file", "--batch"],
            input=refs.encode(),
            cwd=root,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        )
    )
    files = {}
    for name in names:
        header = items.readline().split()
        if header == [f"{base}:{name}".encode(), b"missing"]:
            continue
        require(len(header) == 3 and header[1] == b"blob", f"need source {base}:{name}")
        files[name] = items.read(int(header[2]))
        require(items.read(1) == b"\n", f"truncated source {name}")
    require(not items.read(), "surplus Git responses")
    return files


def replace(source, edits, expected, name):
    """Apply checked replacements to half-open ranges of original lines."""
    lines = source.decode().splitlines(keepends=True)
    end = len(lines)
    for start, stop, replacement in reversed(edits):
        require(0 <= start <= stop <= end, f"bad edit in {name}")
        lines[start:stop] = [replacement]
        end = start
    result = "".join(lines).encode()
    require(sha(result) == expected, f"wrong reconstructed patch input {name}")
    return result


def record(root, name):
    """Authenticate the test group before using even one source fragment."""
    group = read_group(lambda name: regular(root / name).read_bytes())
    missing([group])
    raw = []

    def consume(info, stream):
        data = stream.read(info["bytes"])
        if info["path"] == str(name):
            raw.append(data)

    inspect(group, consume=consume)
    require(len(raw) == 1, f"missing source recipe {name}")
    return parse(raw[0])


def recipe(root):
    plan = record(root, RECIPE)
    require(plan["base"] == REFERENCE, "wrong source revision")
    return {relative(name): item for name, item in plan["files"].items()}


def recover(root, plan, names, *, prior=None):
    result = {}
    for name in names:
        require(name in plan, f"unknown historical input {name}")
        item = plan[name]
        if item is None:
            continue
        # A historical input that has since moved to the data package can be encoded from the empty file. Never consult an untracked local copy.
        source = b""
        if item["input"] is not None:
            path = current(name)
            source = (
                prior[path]
                if prior is not None and path in prior
                else regular(root / path).read_bytes()
            )
            require(sha(source) == item["input"], f"changed source {current(name)}")
        result[name] = replace(source, item["edits"], item["sha256"], name)
    return result


def originals(root, base, names, *, prior=None):
    available = subprocess.run(
        ["git", "cat-file", "-e", f"{base}^{{tree}}"],
        cwd=root,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        check=False,
    )
    if not available.returncode:
        return from_tree(root, base, names)
    require(base == REFERENCE, f"need historical revision {base}")
    return recover(root, recipe(root), names, prior=prior)


def difference(source, target):
    before = source.decode().splitlines(keepends=True)
    after = target.decode().splitlines(keepends=True)
    return [
        [i, j, "".join(after[k:l])]
        for kind, i, j, k, l in difflib.SequenceMatcher(
            None, before, after
        ).get_opcodes()
        if kind != "equal"
    ]


def build(root, tests):
    """Build from the original tree in the maintainer's checkout. Never fetch it."""
    from . import library
    from .patchbase import RECIPES
    from .relocation import revisions

    prior = {}
    if (root / library.LISTING).exists():
        prior = library.validated(
            root, parse(regular(tests / library.MEMBER).read_bytes())
        )
    changes = revisions(lambda path: regular(root / path).read_bytes())
    patches = set()
    for revision, checksum in RECIPES.items():
        data = regular(tests / HISTORY / f"{revision}.json").read_bytes()
        require(sha(data) == checksum, "changed predecessor recipe")
        patches.update(relative(v["source"]) for v in parse(data)["files"].values())
    # Direct patch inputs at the reference revision are also needed by scripts/test/patches. New files appear only on the right.
    manifest = root / current("bench/compare/patches.tsv")
    for row in regular(manifest).read_text().splitlines():
        if row.startswith(REFERENCE + "\t"):
            _, direction, checksum, filename = row.split("\t")
            data = regular(root / relative(filename)).read_bytes()
            require(sha(data) == checksum, f"changed patch {filename}")
            if direction != "staged":
                prefix = "+++ b/" if direction == "reverse" else "--- a/"
                patches.update(
                    relative(line.removeprefix(prefix).split("\t")[0])
                    for line in data.decode().splitlines()
                    if line.startswith(prefix)
                )

    subprocess.run(
        ["git", "cat-file", "-e", f"{REFERENCE}^{{tree}}"], cwd=root, check=True
    )
    names = set(changes) | patches
    targets = from_tree(root, REFERENCE, names)
    plan = {}
    for name in sorted(names):
        key = current(name)
        path = root / key
        if key in prior:
            source = prior[key]
        else:
            source = regular(path).read_bytes() if path.exists() else b""
        target = targets.get(name)
        if name in changes:
            expected, actual = changes[name]
            require(sha(source) == actual, f"changed migration input {name}")
            require(
                ("-" if target is None else sha(target)) == expected,
                f"wrong original {name}",
            )
        if target is None:
            require(name in changes, f"missing patch source {name}")
            plan[name] = None
        elif name in patches:
            # Patch checks must outlive edits to the current implementation.
            # Keep just their original inputs independent of the checkout.
            plan[name] = {
                "patch": True,
                "input": None,
                "edits": [[0, 0, target.decode()]],
                "sha256": sha(target),
            }
        else:
            plan[name] = {
                "input": sha(source) if key in prior or path.exists() else None,
                "edits": difference(source, target),
                "sha256": sha(target),
            }
    require(
        recover(root, plan, names, prior=prior) == targets,
        "different archive reconstruction",
    )
    payload = {"base": REFERENCE, "files": {str(k): v for k, v in plan.items()}}
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode()
    with (tests / RECIPE).open("xb") as f:
        f.write(data)
    print(len(targets), len(plan) - len(targets), len(data), sha(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test_inputs", type=Path)
    build(Path(__file__).resolve().parents[2], cli.parse_args().test_inputs.resolve())
