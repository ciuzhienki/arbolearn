"""Two-arm comparisons, controls, and independently reconstructed root identities."""

import sys
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[5]
sys.path.append(str(BASE / "waves"))
import monitor
import oracle
import workload

board = monitor.board
worker = monitor.worker
require = workload.require
load = workload.load
dump = workload.dump
commitment = workload.commitment
checked = workload.checked
listing = workload.listing
sha = workload.sha
requests = workload.requests
PANELS = workload.PANELS
ARMS = ("ab", "aa")


def sources():
    paths = [
        HERE / name
        for name in (
            "protocol.md",
            "build.py",
            "build.md",
            "worker.rs",
            "mask.patch",
            "panels.py",
            "capture.py",
            "results.py",
            "commitments.json",
        )
    ]
    paths.extend(
        BASE / p
        for p in (
            "segments/layout.rs",
            "segments/kernel.rs",
            "waves/workload.py",
            "waves/monitor.py",
            "waves/oracle.py",
            "waves/world.md",
            "waves/world.rs",
            "waves/adapter.rs",
            "waves/build.py",
        )
    )
    paths.extend(
        ROOT / name
        for name in (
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


def combinations(arm):
    require(arm in ARMS, "unknown comparison")
    for w in (4, 32):
        for n in (1, 64, 1024):
            for b in (32, 128):
                yield w, b, n, "T16"
                if w == 32:
                    yield w, b, n, "T4"
            if arm == "ab" and n != 64:
                for mode in ("F16", "U16", "P16"):
                    yield w, 128, n, mode


def cells(reveals, arm):
    require(commitment(reveals) == load(HERE / "commitments.json"), "wrong panel keys")
    used = set()
    data = {}
    for suffix in PANELS:
        key = reveals[suffix]
        maps = {
            w: 0x74000000 | int(workload.derive(key, f"map/{w}")[:6], 16)
            for w in (4, 32)
        }
        require(len(set(maps.values()) - used) == 2, "duplicate map")
        used.update(maps.values())
        block = {}
        for w, b, n, mode in combinations(arm):
            name = f"{suffix}-{w}-{b}-{n}-{mode}"
            order = int(workload.derive(key, "order/" + arm + "/" + name)[:16], 16)
            block[name] = (w, b, n, maps[w], mode, order)
        for ident in sorted(
            block, key=lambda k: workload.derive(key, "schedule/" + arm + "/" + k)
        ):
            data[ident] = block[ident]
    return data


def roots(w, n, seed):
    # Read only the state ids. The second word per start is not used by the table.
    choices = oracle.starts(seed, 2352 if w == 4 else 1024)
    state = 0xCBF29CE484222325
    for row, _ in islice(choices, n):
        for byte in row.to_bytes(4, "little"):
            state = ((state ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{state:016x}"
