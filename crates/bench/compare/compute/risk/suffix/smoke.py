# usage: python3 -BS smoke.py
"""Compare the original readout and shared controls on two non-study draw IDs."""

import csv
import lzma
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from confirm import Study, replay
from sample_paths import MODES, RUST, build, runner

SEEDS = {"development": 998}
DRAWS = {"development": (31000, 2)}


def previous_records(raw):
    """The common observations, ledger fields, and Direct decisions must match."""
    active = False
    result = {}
    for row in csv.reader(raw.decode().splitlines()):
        kind = row[0]
        if kind == "case":
            active = int(row[2]) >= 2 and row[3] == "96"
            key = tuple(row)
        elif active and kind == "setup":
            result[key, kind] = row[1:]
        elif active and row[1] in MODES:
            if kind == "calls":
                result[key, kind, row[1]] = [x.partition("|")[0] for x in row[2:]]
            elif kind == "evidence":
                result[key, kind, row[1]] = row[2:6]
            elif kind == "policy":
                result[key, kind, row[1]] = row[2:]
    if len(result) != 4 * (1 + 3 * len(MODES)):
        raise ValueError("missing controls")
    return result


def check(work):
    binary = build(work, tests=True)
    prior = work / "prior"
    prior.mkdir()
    baseline = prior / "baseline"
    subprocess.run(
        [
            *RUST,
            "--extern",
            f"arbolearn={work / 'libarbolearn.rlib'}",
            runner.assemble(prior),
            "-o",
            baseline,
        ],
        check=True,
    )
    before = subprocess.run(
        [baseline, "998", "31000", "2"], capture_output=True, check=True
    ).stdout
    output = work / "records"
    runner.collect(binary, output, SEEDS, DRAWS)
    with lzma.open(output / "development.csv.xz") as src:
        after = src.read()
    if previous_records(before) != previous_records(after):
        raise ValueError("changing the fit also changed collection or Direct")
    count = replay(Study(), output, SEEDS, work, DRAWS)
    reject_changes(work / "verify", after, count)
    print(f"Checked {count} policies and rejected altered commands and skill steps.")


def reject_changes(binary, after, count):
    # Change the first observed skill primitive or fixed probe while preserving all totals.
    start = after.index(b"evidence,75,")
    token = after.index(b"\n", start)
    step = after.rindex(b",", start, token) + 2
    probe = after.index(b"|", after.index(b"calls,75,")) + 1
    for index, expected, replacement in ((step, "1", "0"), (probe, "5", "6")):
        changed = bytearray(after)
        if changed[index] != ord(expected):
            raise ValueError("missing command")
        changed[index] = ord(replacement)
        proc = subprocess.run(
            [binary, str(count)], input=changed, capture_output=True, check=False
        )
        if not proc.returncode or b"reconstruct.rs" not in proc.stderr:
            raise ValueError("unrecognized trace corruption")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
