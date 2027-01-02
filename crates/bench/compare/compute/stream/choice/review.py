# usage: python3 -BS review.py --records DIRECTORY [--guard RECORDS] [--every-draw | --collect WORKER] [--jobs N] [--retrained] [--write DIRECTORY]
"""Recheck eligibility before collection or verify every fit and report comparisons."""

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import costs
import results
import screen
import tape
from experiment import BLIND, CALIBRATION, DIR, PANELS, reveal
from records import digest, manifest, require, verify
from verify import verified

# The x86 binary that reconstructed the original calibration sample.
MEASURED = "6eeb73fcb941566d9b4170713722ffd449473f4b3a342fc9a14ddf40c62fd0a9"


def inputs(folder, guard, retrained, seeds, worker):
    require(
        folder.is_dir() and not folder.is_symlink(), "missing choice records directory"
    )
    panels = CALIBRATION if worker else PANELS
    expected = sorted(
        name + suffix for name in panels for suffix in (".jsonl.xz", "-cost.json")
    )
    require(
        sorted(p.name for p in folder.iterdir()) == expected,
        "missing or extra choice records",
    )
    hashes = manifest(folder, expected)
    if worker is None and not retrained:
        require(
            hashes == (DIR / "records.sha256").read_text(), "different choice records"
        )
    verify(DIR / "analysis.sha256", DIR)
    verify(DIR / "screen.sha256", DIR)
    bases = reveal(seeds)
    screen.check(folder, guard, panels, retrained)
    identity = json.loads((folder / "development-cost.json").read_bytes())["worker"]
    require(retrained or identity == MEASURED, "unrecognized measured worker")
    if worker:
        verify(DIR / "worker.sha256", worker.parent)
        require(digest(worker) == identity, "different calibration worker")
    decision, thresholds = screen.screening(folder, guard, bases, retrained)
    require(
        decision == (DIR / "screen.tsv").read_text() and decision.endswith("\t1\n"),
        "calibration did not reproduce",
    )
    require(hashes == manifest(folder, expected), "changed screening files")
    return bases, thresholds


def collect(args, guard):
    worker = args.collect.resolve(strict=True)
    bases, _ = inputs(args.records, guard, args.retrained, args.seeds, worker)
    tape.validate(args.records, bases, False, CALIBRATION)
    print("Calibration reproduced. Starting both panels.", file=sys.stderr, flush=True)
    for name in BLIND:
        command = [
            sys.executable,
            "-BS",
            DIR / "train.py",
            worker,
            args.records,
            name,
            "--guard",
            guard,
            "--seeds",
            args.seeds,
            "--jobs",
            str(args.jobs),
        ]
        if args.retrained:
            command.append("--retrained")
        start = time.monotonic()
        try:
            subprocess.run(command, check=True)
        finally:
            elapsed = time.monotonic() - start
            print(f"{name} elapsed {elapsed:.3f}s", file=sys.stderr, flush=True)


def reports(folder, guard, retrained, every):
    bases, thresholds = inputs(folder, guard, retrained, DIR / "seeds.tsv", None)
    panels, timing = costs.ledger(folder)
    tape.validate(folder, bases, every)
    print("Seeded replay checked", file=sys.stderr, flush=True)
    groups = defaultdict(list)
    for name in BLIND:
        for key, fits in verified(folder, guard, name, bases).items():
            groups[key].extend(fits)
    results.assign(groups, thresholds)
    summary, gates = results.primary(groups)
    return {
        "summary.tsv": summary,
        "gates.tsv": gates,
        "metrics.tsv": results.matrix(groups),
        "frequencies.tsv": results.frequencies(groups),
        "timing.tsv": timing,
        "panels.tsv": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--guard", type=Path)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument(
        "--every-draw",
        action="store_true",
        help="verify the full stochastic tape from seeds",
    )
    parser.add_argument("--write", type=Path)
    parser.add_argument(
        "--collect", type=Path, help="admit and collect both panels with this worker"
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", type=Path, default=DIR / "seeds.tsv")
    args = parser.parse_args()
    guard = args.guard or args.records.parent / "guard"
    if args.collect:
        if args.write or args.every_draw or args.jobs < 1:
            parser.error(
                "collection needs positive jobs and excludes review output options"
            )
        collect(args, guard)
        return
    if args.retrained and args.write is None:
        parser.error("provide a new --write directory to retain fresh timing records")
    tables = reports(args.records, guard, args.retrained, args.every_draw)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, content in tables.items():
            (args.write / name).write_text(content)
    else:
        for name, content in tables.items():
            require((DIR / name).read_text() == content, f"changed {name}")
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    main()
