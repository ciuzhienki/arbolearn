"""Recover patch inputs for revisions outside the public Git history."""

import argparse
import hashlib
import tempfile
from pathlib import Path

from . import history
from .catalog import CATALOG, parse, regular, relative, require
from .samples import restore

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = history.REFERENCE
RECIPES = {
    "78986f976d7ee5ae557e4259fdefa024221c1947": "235688303eb47fc2fdfaef25eee5a6f8f05ead4bea5d768abdfd4b0dfa068335",
    "ae478d1b42e2ecea6b7044007c7d101a1dc89b0c": "38ea077c6bbbc7a8e144017adb91fcad6c2c3403acac15ab1c889d28c2103450",
}


def originals(names):
    """Read only the requested regular files from the archived reference tree."""
    sources = history.originals(ROOT, REFERENCE, names)
    require(sources.keys() == names, "incomplete patch source archive")
    return sources


def export(target, files):
    target.mkdir()
    for name, output in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(output)


def reconstruct(data, base, target):
    """All replacement ranges are zero-based, half-open original line offsets."""
    require(hashlib.sha256(data).hexdigest() == RECIPES[base], "wrong patch recipe")
    plan = parse(data)
    require(
        plan["base"] == base and plan["reference"] == REFERENCE,
        "wrong patch revision",
    )
    files = plan["files"]
    require(files, "empty patch recipe")
    sources = originals({relative(entry["source"]) for entry in files.values()})
    checked = {}
    for name, entry in files.items():
        path = relative(name)
        data = sources[relative(entry["source"])]
        checked[path] = history.replace(data, entry["edits"], entry["sha256"], name)
    export(target, checked)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base")
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    if args.base == REFERENCE:
        plan = history.recipe(ROOT)
        names = {name for name, item in plan.items() if item and item.get("patch")}
        require(names, "missing archived patch inputs")
        export(args.target, history.recover(ROOT, plan, names))
        return
    require(args.base in RECIPES, f"missing base commit {args.base}, check Git history")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory).resolve()
        restore(ROOT, work)
        recipe = work / CATALOG / "history" / f"{args.base}.json"
        reconstruct(regular(recipe).read_bytes(), args.base, args.target)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
