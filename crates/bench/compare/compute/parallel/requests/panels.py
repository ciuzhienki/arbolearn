"""Derive complete map requests, paired method order, and the two fixed panels."""

import sys
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(BASE))
from waves import monitor, oracle, workload

sensors = monitor
reference = oracle
require = workload.require
load = workload.load
dump = workload.dump
checked = workload.checked
listing = workload.listing
sha = workload.sha
commitment = workload.commitment
line = workload.line
requests = workload.requests
PANELS = workload.PANELS
WIDTHS = workload.WIDTHS
SIZES = workload.SIZES
BUDGETS = workload.BUDGETS
MAPS = 4
GROUPS = 5
TIMEOUT = 180
SCOPES = ("fresh", "resident")
OBSERVED = ("binary", "machine", "system", "python", "board")

# These are the registered host and build settings. The worker digest identifies the executable.
REGISTERED = {
    "cpu": "Intel Core i7-10875H",
    "cpu_workers": 1,
    "rustc": "1.101.0",
    "worker": {
        "cuda": True,
        "target_features": ["+avx2", "+fma"],
        "opt_level": 3,
        "codegen_units": 16,
        "remap_paths": True,
    },
    "dependencies": "cached offline libraries without extra target features",
    "CUDARC_CUDA_VERSION": "12080",
    "cubecl": "0.11.4",
    "cuda_toolkit": "13.4",
    "zig": "0.17.1",
    "glibc_target": "2.39",
}


def methods(w, gpu=True):
    require(w in WIDTHS, "unknown game")
    exact = ("dp",) if w == 4 else ("dp", "lazy")
    device = ("g32", "g128") if gpu else ()
    return (*exact, "one", "c32", "c128", *device)


def arms(w, gpu=True):
    return [(scope, method) for scope in SCOPES for method in methods(w, gpu)]


def starts(w, n, seed, group):
    require(w in WIDTHS and n in SIZES and 0 <= group <= GROUPS, "request shape")
    count = 2352 if w == 4 else 1024
    return list(islice(oracle.starts(seed + (group << 32), count), n))


def order(w, word, groups=GROUPS, gpu=True):
    """Yield the forward order, including the warm pair at group zero."""
    stream = oracle.words(word)
    items = arms(w, gpu)
    for _ in range(groups + 1):
        for i in reversed(range(1, len(items))):
            j = oracle.index(stream, i + 1)
            items[i], items[j] = items[j], items[i]
        yield tuple(items)


def derive(reveals):
    commitment(reveals)
    seeds, orders = set(), set()
    schedules = []
    for panel in PANELS:
        key = reveals[panel]
        block = {}
        for i in range(MAPS):
            for w in WIDTHS:
                digest = workload.derive(key, f"requests/map/{i}/{w}")
                seed = 0x78000000 | int(digest[:6], 16)
                require(seed not in seeds, "map collision")
                seeds.add(seed)
                for n in SIZES:
                    name = f"{panel}-{i}-{w}-{n}"
                    digest = workload.derive(key, f"requests/order/{name}")
                    word = int(digest[:16], 16)
                    require(word not in orders, "order collision")
                    orders.add(word)
                    block[name] = (w, n, seed, word)
        names = sorted(
            block, key=lambda name: workload.derive(key, f"requests/schedule/{name}")
        )
        schedules.append([(name, block[name]) for name in names])
    cases = {}
    for i, pair in enumerate(zip(*schedules, strict=True)):
        cases.update(reversed(pair) if i % 2 else pair)
    return cases


def registration(reveals):
    proof = load(HERE / "commitments.json")
    require(commitment(reveals) == proof["panels"], "wrong panel keys")
    require(proof["declared"] == REGISTERED, "wrong registered settings")
    return proof["observed"]


def cells(reveals):
    registration(reveals)
    return derive(reveals)


def sources():
    paths = [
        *HERE.glob("*.rs"),
        *HERE.glob("*.py"),
        HERE / "protocol.md",
        HERE / "commitments.json",
    ]
    paths.extend(
        BASE / name
        for name in (
            "segments/layout.rs",
            "segments/kernel.rs",
            "waves/bounds.rs",
            "waves/build.py",
            "waves/world.md",
            "waves/world.rs",
            "waves/oracle.py",
            "waves/workload.py",
            "waves/monitor.py",
            "neural/build.py",
            "neural/model.rs",
            "neural/device_kernel.rs",
            "warp/algebra.rs",
            "warp/finish.rs",
            "warp/stage.rs",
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
