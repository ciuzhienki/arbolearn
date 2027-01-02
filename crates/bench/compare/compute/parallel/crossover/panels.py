"""Bind the source, independent maps, library order, and balanced clock positions."""

import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(BASE))
from tracking import panels as previous
from waves import monitor, workload

board = monitor.board
worker = monitor.worker
require = workload.require
load = workload.load
dump = workload.dump
checked = workload.checked
listing = workload.listing
sha = workload.sha
requests = workload.requests
derive_digest = workload.derive
roots = previous.roots
PANELS = ("a", "b", "c", "d")
ARMS = ("ab", "ba", "aa", "bb")
FAMILIES = ("games", "holes")
PLAYERS = {"tag": 2, "stations": 1, "dense": 1, "prefix": 2, "holes": 3, "chance": 3}
# The rows form a balanced Latin square. Each ordered neighboring pair occurs once.
SQUARE = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def sources():
    paths = [
        HERE / name
        for name in (
            "binaries.json",
            "commitments.json",
            "protocol.md",
            "build.py",
            "build.md",
            "panels.py",
            "capture.py",
            "results.py",
            "review.py",
        )
    ]
    paths.extend(
        BASE / name
        for name in (
            "holes/build.py",
            "holes/build.md",
            "holes/world.rs",
            "holes/adapter.rs",
            "tracking/build.py",
            "tracking/build.md",
            "tracking/worker.rs",
            "tracking/mask.patch",
            "tracking/panels.py",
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


def commitment(keys):
    require(set(keys) == set(PANELS), "panel names")
    require(len(set(keys.values())) == len(PANELS), "repeated keys")
    require(
        all(len(k) == 64 and bytes.fromhex(k).hex() == k for k in keys.values()),
        "key format",
    )
    return {p: sha(bytes.fromhex(keys[p])) for p in PANELS}


def configurations(family):
    require(family in FAMILIES, "unknown family")
    if family == "games":
        for w, b, n, mode in previous.combinations("ab"):
            yield ("tag" if w == 4 else "stations"), w, b, n, mode
        return
    for layout, w, rows, mode in (
        ("dense", 3, (1, 64), "T16"),
        ("dense", 16, (64, 64), "T16"),
        ("prefix", 8, (64, 1024), "T16"),
        ("holes", 16, (1, 64), "T16"),
        ("chance", 31, (64, 1024), "T16"),
        ("holes", 32, (1024, 1), "T16"),
        ("chance", 32, (64, 1024), "T4"),
        ("chance", 33, (1, 64), "T16"),
    ):
        for b, n in zip((32, 128), rows, strict=True):
            yield layout, w, b, n, mode
    yield "holes", 16, 128, 64, "F16"
    yield "chance", 31, 128, 64, "P16"


def name(panel, config):
    return "-".join(map(str, (panel, *config)))


def order(key, label):
    bits = int(derive_digest(key, "order/" + label)[:4], 16)
    word = bits & 1
    for i in range(8):
        bit = (bits >> (i + 1)) & 1
        word |= (bit | (1 - bit) << 1) << (2 * i + 1)
    return word


def cases(family, panel, key):
    seen = {}
    result = {}
    for config in configurations(family):
        layout, w, b, n, mode = config
        ident = name(panel, config)
        code = "map/" + layout + "/" + str(w)
        prefix = 0x76000000 if family == "games" else 0x77000000
        seed = prefix | int(derive_digest(key, code)[:6], 16)
        require(seen.setdefault(seed, code) == code, "map collision")
        params = (w, b, n, seed, mode, order(key, ident))
        result[ident] = params if family == "games" else (*params, layout)
    return dict(
        sorted(result.items(), key=lambda item: derive_digest(key, "case/" + item[0]))
    )


def derive(keys):
    commitment(keys)
    joint = sha(b"".join(bytes.fromhex(keys[p]) for p in PANELS))
    result = {}
    used = set()
    for i, panel in enumerate(PANELS):
        for j in range(2):
            family = FAMILIES[(i + j) % 2]
            jobs = cases(family, panel, keys[panel])
            seeds = {row[3] for row in jobs.values()}
            require(not seeds & used, "overlapping panels")
            used.update(seeds)
            arms = sorted(ARMS, key=lambda a: derive_digest(joint, family + "/" + a))
            for position in SQUARE[i]:
                result[family, panel, arms[position]] = jobs
    require(set(result) == set(product(FAMILIES, PANELS, ARMS)), "schedule")
    return result


def cells(keys):
    require(commitment(keys) == load(HERE / "commitments.json"), "key mismatch")
    return derive(keys)
