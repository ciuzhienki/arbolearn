"""Derive paired inputs and reconstruct the menu and search workload."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(BASE))
from waves import workload as w

require, dump, load, sha, checked = w.require, w.dump, w.load, w.sha, w.checked
CODES = [
    "s1",
    "su",
    "sr",
    "z1",
    "zu",
    "zr",
    "f1",
    "fu",
    "fr",
    "sp",
    "mr",
    "qu",
    "du",
    "nr",
    "hu",
    "tu",
    "sl",
]
PANELS = tuple("abcdefgh")
ORDERS = ("ab", "ba")
GRID = [(code, b) for code in CODES for b in (2, 32)]


def sources():
    local = "build.py worker.rs adapter.rs inputs.rs menu.patch protocol.md prepare.md cases.py capture.py results.py review.py test_review.py binaries.json commitments.json"
    paths = [HERE / f for f in local.split()]
    paths.extend(BASE / f for f in ("tracking/build.py", "waves/workload.py"))
    paths.extend(
        ROOT / f
        for f in (
            "Cargo.toml",
            "Cargo.lock",
            "crates/device/Cargo.toml",
            "crates/device/Cargo.lock",
        )
    )
    for folder in ("src", "crates/device/src"):
        paths.extend((ROOT / folder).rglob("*.rs"))
    return w.listing(ROOT, paths)


def commitment(keys):
    require(
        set(keys) == set(PANELS) and len(set(keys.values())) == len(PANELS),
        "panel keys",
    )
    require(
        all(len(k) == 64 and bytes.fromhex(k).hex() == k for k in keys.values()),
        "key format",
    )
    return {p: sha(bytes.fromhex(keys[p])) for p in PANELS}


def derive(keys):
    commitment(keys)
    joint = sha(b"".join(bytes.fromhex(keys[p]) for p in PANELS))
    first = set(sorted(PANELS, key=lambda p: w.derive(joint, "menus/first/" + p))[:4])
    jobs = {}
    seeds = set()
    for p in PANELS:
        key = keys[p]
        seed = int(w.derive(key, "menus/table")[:16], 16)
        require(seed not in seeds, "duplicate table seed")
        seeds.add(seed)
        order = {}
        for name, b in GRID:
            reps = (32 if b == 2 else 8) if name[1] == "1" else 2
            label = f"{name}/{b}"
            pattern = int(w.derive(key, "menus/order/" + label)[:16], 16)
            order[w.derive(key, "menus/case/" + label)] = (name, b, seed, reps, pattern)
        require(len(order) == len(GRID), "duplicate case")
        for pair in ORDERS if p in first else reversed(ORDERS):
            jobs[p, pair] = [order[k] for k in sorted(order)]
    return jobs


def request(cells):
    return "".join(" ".join(map(str, row)) + "\n" for row in cells).encode("ascii")


def fnv(words):
    h = 0xCBF29CE484222325
    for word in words:
        for v in word.to_bytes(8, "little"):
            h = ((h ^ v) * 0x100000001B3) % (1 << 64)
    return f"{h:016x}"


def shape(name, seed):
    family, pattern = name
    width = 8 if family == "t" else 32
    legal = {"t": 4, "d": 32, "f": 32}.get(family, 8)
    states = {"r": 2, "l": 4096}.get(pattern, 64)
    n = 1 if pattern == "1" else 64
    rows = []
    for i in range(n):
        state = i if pattern in ("u", "l") else i % 2
        slots = [(seed + 3 * state + 5 * j) % width for j in range(legal)]
        mask = sum(1 << a for a in slots)
        visible = mask
        if family in ("z", "d"):
            visible -= 1 << slots[0]
        elif family == "q" or (family == "m" and i == n - 1):
            visible -= 1 << slots[1]
        rows.append((state, mask, 1 << slots[0], visible))
    return width, states, rows


def profile(name, seed):
    width, _, rows = shape(name, seed)
    return fnv(v for row in rows for v in row), len(rows) * (6 + 4 * width)


def account(name, b, seed, candidate):
    """Count logical entries, never claim measured memory traffic."""
    width, states, rows = shape(name, seed)
    n = len(rows)
    noisy = name[0] == "n"
    scan = vectors = excluded = prepared = 0
    seen = set()
    for state, mask, _, visible in rows:
        count = visible.bit_count()
        if candidate and count < width:
            require(mask.bit_count() - count in (0, 1), "unexpected subset")
            scan += width if mask == visible else mask.bit_length()
        blocked = count < width and (not candidate or mask != visible)
        if blocked:
            vectors += 1
            excluded += width - count
        if blocked or states >= n or noisy or state not in seen:
            prepared += 1
        if not blocked:
            seen.add(state)
    index = not vectors and not noisy and states <= n and width >= 16
    compact = not vectors and not noisy and states <= n // 2
    solved = len(seen) if compact else n
    return (
        n,
        states,
        width,
        scan,
        vectors,
        excluded,
        prepared,
        int(index),
        len(seen) if index else 0,
        n * width if vectors else 0,
        solved,
        solved * b,
    )
