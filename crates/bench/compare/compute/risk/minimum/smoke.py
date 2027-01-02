# usage: python3 -BS smoke.py
"""Compare the common controls with the original reuse collector on four synthetic draws."""

import csv
import hashlib
import lzma
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from check import Paired, verify
from runner import HERE, RUST, build, collect, instrument

PILOT = {"development": (17000, 4)}
SEEDS = {"development": 999}
COMMON = ("0", "25", "50", "75", "u")


def controls(raw, original):
    values = {}
    for row in csv.reader(raw.decode("ascii").splitlines()):
        kind = row[0]
        if kind == "case":
            key = tuple(row)
        elif kind == "setup":
            values[key, kind] = row[1:]
        elif kind == "policy":
            label = row[1]
            if original:
                if not label.startswith(("joint", "tail")):
                    continue
                label = label.removeprefix("joint")
            if label.removeprefix("tail") in COMMON:
                values[key, kind, label] = row[2:]
        elif row[1] in COMMON:
            items = row[2:]
            if not original and kind == "calls":
                items = [token.partition("|")[0] for token in items]
                if any(not token.endswith(":") for token in items):
                    raise ValueError("unexpected prefix")
                items = [token[:-1] for token in items]
            values[key, kind, row[1]] = items
    if len(values) != 4 * 8 * (1 + 4 * len(COMMON)):
        raise ValueError("incomplete synthetic panel")
    return values


def reject_reordered(binary, sample, count):
    """Mark the first unprotected simulation as a probe without changing any totals."""
    offset = sample.index(b"|", sample.index(b"\ncalls,u,")) + 1
    if sample[offset] not in b"01234":
        raise ValueError("expected an initial simulation")
    corrupted = bytearray(sample)
    corrupted[offset] += 5
    replay = subprocess.run(
        [binary, str(count)], input=corrupted, capture_output=True, check=False
    )
    if not replay.returncode or b"state 0 with 96 left" not in replay.stderr:
        raise ValueError("the ordering check missed a changed allocation")


def run(work):
    binary = build(work, test=True)
    previous = work / "previous"
    previous.mkdir()
    baseline = previous / "baseline"
    library = work / "libarbolearn.rlib"
    subprocess.run(
        [
            *RUST,
            "--extern",
            f"arbolearn={library}",
            instrument(previous),
            "-o",
            baseline,
        ],
        check=True,
    )
    original = subprocess.run(
        [baseline, "999", "17000", "4"], capture_output=True, check=True
    ).stdout
    output = work / "records"
    collect(binary, output, SEEDS, PILOT)
    with lzma.open(output / "development.csv.xz") as src:
        sample = src.read()
    if controls(original, True) != controls(sample, False):
        raise ValueError("a shared control changed")
    count = verify(Paired(), output, SEEDS, work, PILOT)
    reject_reordered(work / "verify", sample, count)
    resample = work / "resample"
    subprocess.run([*RUST, "--test", HERE / "resample.rs", "-o", resample], check=True)
    subprocess.run([resample, "--test-threads=1"], check=True)
    print(
        f"Replayed {count} synthetic policies. CSV SHA-256 {hashlib.sha256(sample).hexdigest()}"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
