"""Public cell derivation. Shared input maps and starts for all budgets."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PANELS = ("a", "b")
WIDTHS = (4, 32)
BUDGETS = (32, 128)
SIZES = (1, 64, 1024)
MODES = ("tracking", "serial", "waves", "block", "f4", "f8", "fixed")
NAMES = MODES[:6] + (
    "tree_labels",
    "serial_labels",
    "waves_labels",
    "block_labels",
    "fixed",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    with path.open("x", encoding="ascii") as file:
        print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), file=file)


def load(path):
    return json.loads(path.read_bytes())


def checked(path, data):
    require(path.read_bytes() == data, f"content mismatch at {path.name}")


def listing(base, paths):
    return "".join(
        f"{sha(p.read_bytes())}  {p.relative_to(base).as_posix()}\n"
        for p in sorted(set(paths))
    ).encode()


def sources():
    paths = [
        HERE / name
        for name in (
            "build.py",
            "protocol.md",
            "world.md",
            "workload.py",
            "capture.py",
            "monitor.py",
            "analysis.py",
            "costs.py",
            "records.py",
            "commitments.json",
            "../segments/layout.rs",
            "../segments/kernel.rs",
            "../fronts/selection.tsv",
            "../fronts/protocol.md",
        )
    ]
    paths += list(HERE.glob("*.rs"))
    for folder in ("src", "crates/device/src"):
        paths.extend((ROOT / folder).rglob("*.rs"))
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
    return listing(ROOT, [p.resolve() for p in paths])


def commitment(reveals):
    require(set(reveals) == set(PANELS), "panel keys")
    require(len(set(reveals.values())) == len(PANELS), "identical keys")
    require(
        all(len(k) == 64 and k == bytes.fromhex(k).hex() for k in reveals.values()),
        "key format",
    )
    return {p: sha(bytes.fromhex(reveals[p])) for p in PANELS}


def derive(key, name):
    return sha(bytes.fromhex(key) + b"/" + name.encode("ascii"))


def workloads(reveals):
    require(commitment(reveals) == load(HERE / "commitments.json"), "key mismatch")
    cells = {}
    used = {817, 1974, 0, 2**32 - 1}
    for panel in PANELS:
        key = reveals[panel]
        members = {}
        for width in WIDTHS:
            seed = int(derive(key, f"map/{width}")[:8], 16)
            require(seed not in used, "map collision")
            used.add(seed)
            for budget in BUDGETS:
                for count in SIZES:
                    name = f"{panel}-{width}-{budget}-{count}"
                    members[name] = (width, budget, count, seed)
        for name in sorted(members, key=lambda name: derive(key, name)):
            cells[name] = members[name]
    return cells


def line(name, dimensions):
    return (" ".join(map(str, (name, *dimensions))) + "\n").encode()


def requests(cells):
    return b"".join(line(k, v) for k, v in cells.items())


def profiles(reveals):
    trials = [(f"a-32-128-{n}", name) for n in (1, 1024) for name in MODES]
    return sorted(trials, key=lambda pair: derive(reveals["a"], "/".join(pair)))
