"""Apply the crossover schedule to fresh maps and the three bypass modes."""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from crossover import panels as prior

ROOT = prior.ROOT
PANELS, ARMS = prior.PANELS, prior.ARMS
FAMILIES = ("games",)
PLAYERS = {"tag": 2, "stations": 1}
board = prior.board
load, dump, listing = prior.load, prior.dump, prior.listing
require, checked, sha = prior.require, prior.checked, prior.sha
commitment, name = prior.commitment, prior.name
roots, requests = prior.roots, prior.requests


def worker(args, request, timeout):
    """Retain failed process diagnostics separately from the clock stream."""
    before = time.monotonic_ns()
    result = subprocess.run(
        args, input=request, capture_output=True, check=True, timeout=timeout
    )
    elapsed = time.monotonic_ns() - before
    if result.stderr:
        sys.stderr.write(result.stderr.decode("utf-8", errors="replace"))
    return result.stdout, elapsed


def sources():
    paths = [
        HERE / file
        for file in (
            "binaries.json",
            "commitments.json",
            "protocol.md",
            "prepare.md",
            "build.md",
            "prefix.patch",
            "probe.rs",
            "build.py",
            "panels.py",
            "capture.py",
            "results.py",
            "review.py",
            "test_prefix.py",
        )
    ]
    paths.extend(
        BASE / file
        for file in (
            "crossover/protocol.md",
            "crossover/test_crossover.py",
            "crossover/build.py",
            "crossover/panels.py",
            "crossover/capture.py",
            "crossover/results.py",
            "crossover/review.py",
            "tracking/build.py",
            "tracking/mask.patch",
            "tracking/panels.py",
            "tracking/worker.rs",
            "segments/layout.rs",
            "segments/kernel.rs",
            "waves/build.py",
            "waves/workload.py",
            "waves/monitor.py",
            "waves/oracle.py",
            "waves/world.md",
            "waves/world.rs",
            "waves/adapter.rs",
        )
    )
    paths.extend(
        ROOT / file
        for file in (
            "Cargo.toml",
            "Cargo.lock",
            "crates/device/Cargo.toml",
            "crates/device/Cargo.lock",
            "crates/envs/Cargo.toml",
        )
    )
    for directory in ("src", "crates/device/src"):
        paths.extend((ROOT / directory).rglob("*.rs"))
    return listing(ROOT, paths)


def configurations(family):
    require(family == "games", "unknown family")
    for w, b, n, mode in prior.previous.combinations("aa"):
        yield ("tag" if w == 4 else "stations"), w, b, n, mode
    for layout, w in (("tag", 4), ("stations", 32)):
        for mode in ("T2", "D16", "G16"):
            yield layout, w, 128, 64, mode


def draw(key, label):
    return prior.derive_digest(key, "prefix/" + label)


def order(key, label):
    bits = int(draw(key, "order/" + label)[:4], 16)
    word = bits & 1
    for i in range(8):
        bit = (bits >> (i + 1)) & 1
        word |= (bit | (1 - bit) << 1) << (2 * i + 1)
    return word


def cases(panel, key):
    jobs = {}
    for config in configurations("games"):
        layout, w, b, n, mode = config
        ident = name(panel, config)
        seed = 0x79000000 | int(draw(key, f"map/{layout}/{w}")[:6], 16)
        jobs[ident] = (w, b, n, seed, mode, order(key, ident))
    return dict(sorted(jobs.items(), key=lambda item: draw(key, "case/" + item[0])))


def derive(keys):
    commitment(keys)
    joint = sha(b"".join(bytes.fromhex(keys[p]) for p in PANELS))
    arms = sorted(ARMS, key=lambda arm: draw(joint, "games/" + arm))
    result, used = {}, set()
    for panel, positions in zip(PANELS, prior.SQUARE, strict=True):
        jobs = cases(panel, keys[panel])
        seeds = {row[3] for row in jobs.values()}
        require(
            len(jobs) == 24 and len(seeds) == 2 and not seeds & used, "panel coverage"
        )
        used.update(seeds)
        for position in positions:
            result["games", panel, arms[position]] = jobs
    return result


def cells(keys):
    require(commitment(keys) == load(HERE / "commitments.json"), "key mismatch")
    return derive(keys)
