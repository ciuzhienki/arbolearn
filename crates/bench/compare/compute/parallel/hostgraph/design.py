"""Deterministic host graph schedule and source bindings. No device access."""

import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent))
from endplay.training import forward

PANEL = 256
SIZES = (1, 4, 32, 128)
MATH = ("fma", "winograd")
ROUTES = ["direct", "fixed", "graph"]
ORDERS = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0], [1, 0, 2], [0, 2, 1]]
NAMES = ("final.f32", "development.txt")
CHECKS = "_residual::cuda::cache::hostgraph::checks::"
TEST = "_residual::cuda::cache::hostgraph::profile::matched_host_predictions"


def check(flag, message):
    if not flag:
        raise ValueError(message)


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def write(path, raw):
    with path.open("xb") as f:
        f.write(raw)


def save(path, value):
    write(path, canonical(value))


def load(path):
    raw = path.read_bytes()
    value = json.loads(raw)
    check(raw == canonical(value), f"noncanonical {path.name}")
    return value


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    check(path.is_file() and not path.is_symlink(), f"missing regular file {path.name}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def listing(paths, root=ROOT):
    return "".join(
        f"{sha(p)}  {p.relative_to(root).as_posix()}\n" for p in sorted(paths)
    ).encode()


def library():
    inventory = ROOT / "crates/bench/measurements/compute.sha256"
    paths = [ROOT / row[66:] for row in inventory.read_text().splitlines()]
    check(
        all(p == p.resolve() and p.is_relative_to(ROOT) for p in paths), "library paths"
    )
    return digest(listing(paths))


def sources():
    extra = [
        "crates/bench/measurements/compute.sha256",
        "crates/bench/compare/python/panel_check.py",
        "crates/bench/compare/python/trials.py",
        "crates/bench/compare/compute/parallel/waves/monitor.py",
        "crates/bench/compare/compute/parallel/endplay/records.sha256",
        "crates/bench/compare/compute/parallel/endplay/training/forward.py",
        "crates/bench/compare/compute/parallel/endplay/training/source.py",
    ]
    return listing(
        [
            *HERE.glob("*.rs"),
            *HERE.glob("*.py"),
            HERE / "protocol.md",
            HERE / "amendment.md",
            HERE / "initial.sha256",
            HERE / "worker.json",
            *(ROOT / path for path in extra),
        ]
    )


def identity():
    raw = sources()
    check(raw == (HERE / "source.sha256").read_bytes(), "changed experiment")
    worker = load(HERE / "worker.json")
    check(library() == worker["library"], "different measured library")
    for name, expected in worker["modules"].items():
        check(sha(HERE / name) == expected, f"changed {name}")
    check(
        set(worker["modules"]) == {"hostgraph.rs", "checks.rs", "profile.rs"},
        "worker modules",
    )
    return digest(raw), worker


def features(folder):
    old = HERE.parent / "endplay/records.sha256"
    index = {r[66:]: r[:64] for r in old.read_text().splitlines()}
    for name in NAMES:
        check(
            sha(folder / name) == index["input/" + name] == forward.source.FILES[name],
            name,
        )
    rows = (folder / NAMES[1]).read_bytes().splitlines()
    check(len(rows) == PANEL, "development panel")
    data = bytearray()
    for row in rows:
        own, opp, to_move, passes = map(int, row.split())
        check(
            (own | opp).bit_count() == 50 and to_move in (0, 1) and passes == 0, "board"
        )
        data.extend(struct.pack("<128f", *forward.encode(own, opp)))
    check(
        digest(data) == load(HERE / "worker.json")["features_sha256"],
        "changed features",
    )
    return bytes(data)


def schedule():
    # Reverse the first eight processes, then rotate by three.
    first = [(MATH[i % 2], n) for i, n in enumerate((1, 32, 4, 128, 128, 4, 32, 1))]
    return [
        (r, math, n)
        for r, group in enumerate((first, first[::-1], first[3:] + first[:3]))
        for math, n in group
    ]


def calls(restart, n):
    result = []
    for block in range(6):

        def key(anchor, block=block):
            return digest(f"hostgraph/1/{restart}/{n}/{block}/{anchor}".encode("ascii"))

        for a in sorted(range(6), key=key):
            result.append([a * (PANEL - n) // 5, (a + block + 2 * restart) % 6])
    return result


def plan():
    return [[r, math, n, calls(r, n)] for r, math, n in schedule()]


def jobs():
    """Replayable input descriptors omit only machine-specific directory names."""
    return [
        {
            "math": mode,
            "rows": n,
            "calls": calls,
            "weights": NAMES[0],
            "features": "features.f32",
        }
        for _, mode, n, calls in plan()
    ]


def inventory(folder):
    files = list(folder.rglob("*"))
    check(not any(f.is_symlink() for f in files), "link in records")
    return listing([f for f in files if f.is_file()], folder)
