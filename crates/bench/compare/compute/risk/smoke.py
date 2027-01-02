# usage: python3 -BS smoke.py
"""Compile small offline controls for both collectors and the independent verifiers."""

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "reuse"))

from fresh import instrument
from sample import HERE, RUST, build

PILOT = ("999", "10000", "4")


def records(raw, followup):
    """Compare first-command votes and the complete original ledgers."""
    result = {}
    for row in csv.reader(raw.decode().splitlines()):
        if row[0] == "case":
            key = tuple(row[1:6])
        elif row[0] == "calls":
            result[key, row[1]] = [x.split(":")[:9] for x in row[2:]]
        elif row[0] == "policy":
            label = row[1]
            if followup:
                if not label.startswith(("first", "old")):
                    continue
                label = label.replace("first", "joint").replace("old", "plain")
            elif not label.startswith(("joint", "plain")):
                continue
            result[key, label] = row[2:]
    return result


def rejects(args, data):
    modified = data.splitlines()
    for i, line in enumerate(modified):
        if line.startswith(b"policy,"):
            _, _, policy, *scores = line.split(b",")
            if args[0].name == "evidence":
                wrong = (b"1" if policy.startswith(b"0") else b"0") + policy[1:]
                modified[i] = line.replace(policy, wrong, 1)
            else:
                modified[i] = line.replace(scores[0], b"nan", 1)
            break
    result = subprocess.run(
        args, check=False, input=b"\n".join(modified) + b"\n", capture_output=True
    )
    if result.returncode == 0:
        raise ValueError("the verifier accepted a modified record")


def run(work):
    collector = build(work)
    flags = ["--extern", f"arbolearn={work / 'libarbolearn.rlib'}"]
    for target in ("collect", "forward"):
        test = work / f"{target}-test"
        subprocess.run(
            [*RUST, "--test", *flags, HERE / f"{target}.rs", "-o", test], check=True
        )
        subprocess.run([test, "--test-threads=1"], check=True)
    other = work / "observed"
    subprocess.run([*RUST, *flags, instrument(work), "-o", other], check=True)
    original, observed = (
        subprocess.run([binary, *PILOT], capture_output=True, check=True).stdout
        for binary in (collector, other)
    )
    if records(original, False) != records(observed, True):
        raise ValueError("observing simulations changed the original choices")
    streamed = b"".join(
        r
        for r in observed.splitlines(keepends=True)
        if r.startswith((b"case,", b"policy,"))
    )
    for label, path, data in (
        ("evidence", "reuse/replay.rs", observed),
        ("scores", "forward.rs", streamed),
    ):
        binary = work / label
        subprocess.run([*RUST, HERE / path, "-o", binary], check=True)
        args = [binary, str(int(PILOT[2]) * 4 * 2 * 60)]
        subprocess.run(args, input=data, capture_output=True, check=True)
        rejects(args, data)
    print("Pilot CSV SHA-256", hashlib.sha256(original).hexdigest())


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with TemporaryDirectory() as directory:
        run(Path(directory))
