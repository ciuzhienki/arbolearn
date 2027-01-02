"""Authenticate the shareable members of a study without its private run logs."""
# usage: python3 -BS published.py [--records DIRECTORY] [GROUP ...]

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = {
    "engines": "45dbeebe229b9813fabecb18e8e3304cd419e312b4f269cecbc0c47d8bd98959",
    "training-turing": "47d9c0e12bfa6f27317c846b01944d6c64b37f46e3654be8006ea0c02bb2b3ad",
    "mdp-screening": "4aa64dbe07e0ba814cca98ff9414401cc4ae7978d8a5a2950227600ee598a05d",
    "feedback-erase": "b5274556dc8471302ceac06ab31379e5ce9727e83b6affce673d658835fc144d",
    "feedback-learn": "d962f3c01c4c990b65b2830c14be72715ed3626abf5442c2c72e64bd4c95e945",
}


def verify(directory, study):
    """Hash the exact name and digest of every member, including unexpected files."""
    if not directory.is_dir() or directory.absolute() != directory.resolve():
        raise ValueError(f"expected a regular study directory: {directory}")
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*"), key=lambda p: p.as_posix()):
        if path.is_symlink():
            raise ValueError(f"unexpected link: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"expected a regular file: {path}")
        name = path.relative_to(directory).as_posix()
        with path.open("rb") as stream:
            key = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(f"{key}  records/{study}/{name}\n".encode())
    if digest.hexdigest() != INPUTS[study]:
        raise ValueError(f"changed public measurements for {study}")


def replay(program, *args, numpy=False, expected=None):
    """Run only the local readers. Measurements supply no commands."""
    command = [sys.executable, "-B" if numpy else "-BS", program, *args]
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    if expected is None:
        subprocess.run(command, check=True, env=env)
    elif subprocess.check_output(command, env=env) != expected.read_bytes():
        raise ValueError(f"published tables differ from {expected}")


def review(study, raw):
    print(f"Checking {study}", flush=True)
    # The accelerator readers also expose their own --published entry points.
    if study == "engines":
        replay(HERE / "python/engines/replay.py", "--published", raw)
        return
    if study == "training-turing":
        folder = HERE / "training/turing"
        replay(folder / "audit.py", "--published", raw, "--aligned")
        replay(folder / "reference.py", raw / "screen/results/trace.json", numpy=True)
        return
    verify(raw, study)
    feedback = HERE / "compute/parallel/feedback/batch"
    if study == "mdp-screening":
        folder = HERE / "compute/width/screening/permanent"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit"
            replay(folder / "audit.py", raw, out)
            digest = hashlib.sha256((out / "cells.tsv").read_bytes()).hexdigest()
            if (
                digest
                != "13808ceb02ca99e3717cca3cdf64c93cdd10c617bf60f7554af387029437c210"
            ):
                raise ValueError("changed MDP intervals")
            replay(folder / "matrix.py", out, expected=folder / "matrix.md")
        zero = raw / "zero"
        replay(
            folder / "zero/assess.py", zero / "packet/records/arm.tsv", zero / "x86.tsv"
        )
    elif study == "feedback-erase":
        replay(feedback / "erase/metrics.py", raw / "legacy", raw)
        replay(feedback / "erase/audit.py", raw)
    elif study == "feedback-learn":
        games = feedback / "coupled/learn/games"
        replay(games / "selection.py", raw)
        replay(games / "independent.py", raw, raw / "results", numpy=True)
        replay(games / "tables.py", raw, expected=games / "tables.md")
    else:
        raise ValueError(f"no reader for {study}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, default=Path("bench/measurements/records"))
    cli.add_argument("groups", nargs="*", metavar="GROUP")
    args = cli.parse_args()
    if unknown := set(args.groups).difference(INPUTS):
        cli.error(f"unknown groups: {sorted(unknown)}")
    for name in args.groups or INPUTS:
        review(name, args.records / name)
