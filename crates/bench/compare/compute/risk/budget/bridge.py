"""Build the collector and the independent evidence replay in private scratch space."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RISK = HERE.parent
sys.path.insert(0, str(RISK / "commitment"))

import verify
from check import forward, prefix_row, require, scores, take
from design import bounds, table, tail
from results import lower, upper, widths
from trial import ROOT, RUST, assemble, digest, edit, runner

__all__ = (
    "bounds",
    "forward",
    "lower",
    "prefix_row",
    "scores",
    "table",
    "tail",
    "take",
    "upper",
    "widths",
)

SELECT = {"development": (384, 0), "validation": (384, 0)}
BLIND = {"blind1": (2048, 256), "blind2": (2048, 256)}
THRESHOLDS = (1, 2, 3, 4, 6, 8, 16)
FIXED = ("Primitive", "Force", "Suffix", "Interrupt")
BANDS = {2: "rare", 3: "delayed", 4: "middle", 5: "triangle"}
ORDER = ("Quota", "Rotation", "Early", "Fixed", "Length")


def keys(path, panels):
    old = {
        int(row.split()[1]) >> 18
        for name in (".", "reuse", "minimum", "suffix", "commitment", "execution")
        for row in (RISK / name / "seeds.tsv").read_text().splitlines()
    }
    hashes = dict(
        line.split() for line in (HERE / "commitments.tsv").read_text().splitlines()
    )
    values = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        k, n = raw.decode().split()
        value = int(n)
        require(
            k not in values and hashlib.sha256(raw).hexdigest() == hashes.get(k),
            "wrong seed commitment",
        )
        require(0 <= value < 2**64 and value >> 18 not in old, "overlapping seeds")
        values[k] = value
        old.add(value >> 18)
    require(set(panels) <= values.keys(), "missing seed")
    return values


def inventory():
    lines = (HERE / "source.sha256").read_text().splitlines()
    for line in lines:
        expected, file = line.split("  ")
        require(digest(ROOT / file) == expected, f"changed source {file}")
    require(
        len(lines) > 50 and any(x.endswith("/budget/protocol.md") for x in lines),
        "missing source hashes",
    )


def build(work):
    library, binary = work / "libarbolearn.rlib", work / "collect"
    path = assemble(work)
    shutil.copyfile(HERE / "allocate.rs", path.parent / "allocate.rs")
    text = path.read_text()
    header, _ = text.split("fn collect(")
    before, rest = header.split("#[derive(Default, Clone, Copy)]\nstruct Clock")
    body = "type Hist" + rest.split("type Hist")[1]
    path.write_text(before + body + (HERE / "driver.rs").read_text())
    subprocess.run(
        [
            *RUST,
            "--cfg",
            'feature="search"',
            "--crate-type=lib",
            "--crate-name=arbolearn",
            ROOT / "src/lib.rs",
            "-o",
            library,
        ],
        check=True,
    )
    subprocess.run(
        [*RUST, "--extern", f"arbolearn={library}", path, "-o", binary], check=True
    )
    return binary


def checker(work):
    """Reconstruct the two rounds separately, then combine accepted histograms."""
    binary = work / "check"
    if not binary.exists():
        path = verify.verifier(work)
        edit(
            path,
            (
                (
                    "let mut paired = vec![];",
                    """let mut paired = vec![];
    let mut first: Option<Model> = None;
    let mut slot = 0;""",
                ),
                (
                    "let mut steps = merge(&h, &[1, 2]);",
                    """let mut all = reconstruct::extend(&h, fields[6], &orders);
                assert_eq!(cap, [96, 96, 144, 192][slot]);
                if slot == 0 {
                    first = Some(all.clone());
                } else if slot == 1 {
                    all = merge(&[all, first.take().unwrap()], &[1]);
                }
                slot = (slot + 1) % 4;
                let mut steps = all.clone();""",
                ),
                (
                    "decide(&setup, &reconstruct::extend(&h, fields[6], &orders))",
                    "decide(&setup, &all)",
                ),
            ),
        )
        subprocess.run([*RUST, path, "-o", binary], check=True)
    return binary


def collect(binary, folder, seeds, panels, choice=None):
    key = "BRIDGE_GRID"
    previous = os.environ.get(key)
    os.environ[key] = (
        "select" if choice is None else ",".join(str(choice[k]) for k in ORDER)
    )
    try:
        runner.collect(binary, folder, {p: seeds[p] for p in panels}, panels)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
