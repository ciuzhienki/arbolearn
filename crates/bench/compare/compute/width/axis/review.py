"""Verify both archived runs or every non-clock decision in a new single-CPU run."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

from analysis import ledger, report
from build import HERE, check_lock, digest, sources
from plan import STAGES, encode, jobs
from records import parse, require, select

ARCHES = ("aarch64", "x86_64")


def collect(worker, folder):
    folder.mkdir()
    chosen = {}
    for name in STAGES:
        group = jobs(name, chosen)
        proc = subprocess.run(
            [worker.resolve()], input=encode(group), stdout=subprocess.PIPE, check=False
        )
        (folder / f"{name}.tsv.gz").write_bytes(gzip.compress(proc.stdout, mtime=0))
        proc.check_returncode()
        if name == "select":
            cases, _ = parse(proc.stdout, group)
            chosen, _, selection = select(cases[2:])
            require(
                selection.encode() == (HERE / "selection.tsv").read_bytes(),
                "selection mismatch",
            )


def replay(folder, fresh):
    stages = {}
    choice = ({}, {}, "")
    outputs = {}
    fingerprints = {}
    for name in STAGES:
        group = jobs(name, choice[0])
        for arch in ("",) if fresh else ARCHES:
            path = folder / (f"{arch}.{name}.tsv.gz" if arch else f"{name}.tsv.gz")
            data = path.read_bytes()
            outputs[path.name] = digest(data)
            cases, decisions = parse(gzip.decompress(data), group)
            stages[arch, name] = cases
            stamp = {"job": digest(encode(group)), "decisions": decisions}
            require(
                fingerprints.setdefault(name, stamp) == stamp,
                f"CPU disagreement in {name}",
            )
        if name == "select":
            choice = select(cases[2:])
    require(
        sorted(outputs) == sorted(x.name for x in folder.iterdir()), "unexpected files"
    )
    key = "" if fresh else ARCHES[0]
    results = report({s: stages[key, s] for s in STAGES}, choice)
    if not fresh:
        results["mirror"] = ledger({s: stages[ARCHES[1], s] for s in STAGES})
    return outputs, fingerprints, results


def review(folder, fresh):
    outputs, fingerprints, results = replay(folder, fresh)
    lock = json.loads((HERE / "observations.json").read_bytes())
    require(lock["stages"] == fingerprints, "decision fingerprint mismatch")
    if not fresh:
        require(lock["records"] == outputs, "archive digest mismatch")
    for name, text in results.items():
        if not fresh or name in ("detail", "selection", "worst"):
            require(
                (HERE / f"{name}.tsv").read_bytes() == text.encode(), f"changed {name}"
            )
    if fresh:
        print(
            "Fresh decisions and work agree. New clocks have no effect on the registered gates."
        )
    else:
        print("Both archives agree on all deterministic fields. Verified every table.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--records", type=Path)
    kind.add_argument("--fresh", type=Path)
    parser.add_argument(
        "--worker", type=Path, help="Collect into a new --fresh directory first."
    )
    args = parser.parse_args()
    if args.worker and not args.fresh:
        parser.error("use --worker with --fresh")
    check_lock()
    list(sources())
    if args.worker:
        collect(args.worker, args.fresh)
    review(args.records or args.fresh, bool(args.fresh))
