"""Derive committed workloads and isolated profiles without loading a model."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[4]
sys.path.insert(0, str(BASE))
from waves import monitor, oracle, workload

sensors = monitor
reference = oracle
commitment = workload.commitment
load = workload.load
dump = workload.dump
sha = workload.sha
listing = workload.listing
checked = workload.checked
line = workload.line
requests = workload.requests
require = workload.require
PANELS = workload.PANELS
SIZES = workload.SIZES
BUDGETS = workload.BUDGETS
TASKS = ((4, "local"), (32, "local"), (32, "net"))


def methods(width):
    require(width in (4, 32), "unsupported width")
    return ("g", "s", "a") if width == 4 else ("g", "s", "w", "a")


def name(panel, w, b, n, kind):
    return f"{panel}-{w}-{b}-{n}-{kind}"


def weights():
    return load(BASE / "neural" / "commitments.json")["weights"]


def sources():
    paths = [
        *HERE.glob("*.rs"),
        *(
            HERE / p
            for p in (
                "build.py",
                "protocol.md",
                "algebra.md",
                "panels.py",
                "capture.py",
                "results.py",
                "review.py",
                "commitments.json",
            )
        ),
        *(
            BASE / "waves" / p
            for p in (
                "world.rs",
                "bounds.rs",
                "workload.py",
                "monitor.py",
                "oracle.py",
                "build.py",
            )
        ),
        *(
            BASE / "neural" / p
            for p in (
                "device_kernel.rs",
                "model.rs",
                "build.py",
                "training.md",
                "training.sha256",
                "train.rs",
                "train_test.rs",
                "commitments.json",
            )
        ),
        *(BASE / "segments" / p for p in ("kernel.rs", "layout.rs")),
        *(
            ROOT / p
            for p in (
                "Cargo.toml",
                "Cargo.lock",
                "crates/device/Cargo.toml",
                "crates/device/Cargo.lock",
                "crates/envs/Cargo.toml",
            )
        ),
    ]
    for folder in ("src", "crates/device/src"):
        paths.extend((ROOT / folder).rglob("*.rs"))
    return listing(ROOT, paths)


def derive(reveals):
    commitment(reveals)
    used = set()
    cases = {}
    for panel in PANELS:
        key = reveals[panel]
        seeds = {
            w: 0x75000000 | int(workload.derive(key, f"map/{w}")[-6:], 16)
            for w in (4, 32)
        }
        used.update(seeds.values())
        entries = {
            name(panel, w, b, n, kind): (w, b, n, seeds[w], kind)
            for w, kind in TASKS
            for b in BUDGETS
            for n in SIZES
        }
        for k in sorted(entries, key=lambda k: workload.derive(key, k)):
            cases[k] = entries[k]
    require(len(used) == 4, "map collision")
    return cases


def cells(reveals):
    proof = load(HERE / "commitments.json")
    require(
        proof == {"panels": commitment(reveals), "weights": weights()},
        "panel keys or checkpoint changed",
    )
    return derive(reveals)


def profiles(reveals):
    jobs = [
        (name("a", w, 128, n, kind), method)
        for w, kind in TASKS
        for n in (1, 1024)
        for method in methods(w)
    ]
    return sorted(jobs, key=lambda job: workload.derive(reveals["a"], "/".join(job)))
