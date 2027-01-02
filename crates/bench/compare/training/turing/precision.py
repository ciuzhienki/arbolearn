"""Read-only precision review. The full mode recomputes both float64 controls."""
# usage: python3 -B precision.py DIRECTORY [--full]

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import accuracy
import accuracy_review
import graphics_review
import option
import probe
import sensitivity
from accuracy import require
from panel import sha


def fingerprint(path):
    files = [
        p
        for p in path.iterdir()
        if p.name in {"design.json", "end.txt", "original.log", "forced.log"}
        or p.name.endswith((".npz", ".json.gz"))
    ]
    lines = "".join(f"{sha(p)}  {p.name}\n" for p in sorted(files))
    return hashlib.sha256(lines.encode()).hexdigest()


def integration(root, gpu):
    directory = root / ("option-cuda" if gpu else "option-cpu")
    config = json.loads((directory / "design.json").read_text())
    require(len(set(config["workers"].values())) == 2, "identical programs")
    expected = set()
    for tag, arm, reference in option.cases(root, gpu):
        path = directory / f"{tag}.json.gz"
        with gzip.open(path, "rt") as f:
            option.compare(reference, json.load(f), arm == "wider")
        expected.add(path)
    require(len(expected) == (30 if gpu else 60), "missing cases")
    require(expected == set(directory.glob("*.json.gz")), "extra cases")
    print(directory.name, len(expected), "matched", flush=True)


def run(root, full):
    manifest = Path(__file__).with_suffix(".sha256")
    for line in manifest.read_text().splitlines():
        digest, folder = line.split("  ")
        require(digest == fingerprint(root / folder), f"changed {folder}")
    for phase in accuracy.SIZES:
        jobs = list(accuracy.recorded(root / phase, phase))
        print("verified", phase, len(jobs), "CPU inputs", flush=True)
    for gpu in (False, True):
        integration(root, gpu)
    probe.compare(root, root / "probe", archived=True)
    if not full:
        return
    for phase in accuracy.SIZES:
        print("replay", phase, flush=True)
        accuracy_review.summary(root / phase, None, phase)
        folder = root / "graphics" / phase
        jobs = json.loads((folder / "design.json").read_text())["jobs"]
        graphics_review.check(folder, jobs, phase)
    for gpu in (False, True):
        sensitivity.panel(root, gpu)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--full", action="store_true")
    opts = cli.parse_args()
    run(opts.directory, opts.full)
