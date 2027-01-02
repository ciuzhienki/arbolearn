"""Committed maps, hardware workloads and immutable implementation dependencies."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[4]
sys.path.append(str(BASE / "waves"))
import costs
import monitor
import records
import workload

sensors = monitor
workspace = costs.workspace
ints = records.ints
paired = records.paired
tree_bytes = records.tree_bytes

METHODS = (
    "credit",
    "depth",
    "tree",
    "unique",
    "table",
    "cached",
    "one",
    "lookup",
    "t16",
    "t4",
    "f4",
    "f8",
    "successors",
    "refill",
)
TIMED = METHODS + ("tree_fill", "one_fill")
EXPECTED = (0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 4, 5, 1, 1)
COMPARISONS = ((2, 0), (2, 1), (3, 2), (12, 6))
PROFILED = (0, 1, 2, 3, 4, 5, 6, 7, 12, 13)
require = workload.require
load = workload.load
sha = workload.sha
checked = workload.checked
dump = workload.dump
listing = workload.listing
commitment = workload.commitment
requests = workload.requests
line = workload.line
SIZES = workload.SIZES
BUDGETS = workload.BUDGETS
PANELS = workload.PANELS


def sources():
    paths = [
        HERE / p
        for p in (
            "build.py",
            "training.md",
            "training.sha256",
            "train.rs",
            "model.rs",
            "train_test.rs",
            "protocol.md",
            "network.rs",
            "runner.rs",
            "device.rs",
            "device_kernel.rs",
            "one.rs",
            "inputs.py",
            "capture.py",
            "score.py",
            "formatting.py",
            "commitments.json",
        )
    ]
    paths.extend(
        BASE / "waves" / p
        for p in (
            "workload.py",
            "monitor.py",
            "costs.py",
            "records.py",
            "world.md",
            "world.rs",
            "build.py",
            "bounds.rs",
            "flat.rs",
            "adapter.rs",
            "fixed.rs",
        )
    )
    paths.extend(
        BASE / p
        for p in ("segments/kernel.rs", "segments/layout.rs", "fronts/selection.tsv")
    )
    paths.extend(
        ROOT / p
        for p in (
            "Cargo.toml",
            "Cargo.lock",
            "crates/device/Cargo.toml",
            "crates/device/Cargo.lock",
            "crates/envs/Cargo.toml",
        )
    )
    for folder in ("src", "crates/device/src"):
        paths.extend((ROOT / folder).rglob("*.rs"))
    return listing(ROOT, paths)


def cells(reveals):
    require(
        commitment(reveals) == load(HERE / "commitments.json")["panels"], "key mismatch"
    )
    cases = {}
    seen = set()
    for panel in PANELS:
        k = reveals[panel]
        seed = 0x72000000 | int(workload.derive(k, "map")[-6:], 16)
        require(seed not in seen, "map collision")
        seen.add(seed)
        shapes = {
            f"{panel}-32-{b}-{n}": (32, b, n, seed) for n in SIZES for b in BUDGETS
        }
        for name in sorted(shapes, key=lambda name: workload.derive(k, name)):
            cases[name] = shapes[name]
    return cases


def profiles(reveals):
    jobs = [(f"a-32-128-{n}", METHODS[m]) for n in (1, 1024) for m in PROFILED]
    return sorted(jobs, key=lambda p: workload.derive(reveals["a"], "/".join(p)))
