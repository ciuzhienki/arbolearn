"""Frozen tasks, seeds, and experiment source fingerprints."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PANELS = {"dev": 32, "validation": 32, "blind-a": 96, "blind-b": 96}
WIDTHS = {"lake": 4, "cliff": 4, "contracts": 32, "stock": 24, "lake8": 4}
DRAWS = {
    "lake": 2112,
    "cliff": 7104,
    "contracts": 12288,
    "stock": 27648,
    "lake8": 10176,
}
SEVERE = {"lake": 0.02, "cliff": 5.0, "contracts": 0.5, "stock": 0.05, "lake8": 0.02}
POOL = 8
BUDGETS = (32, 128)
DEFAULT = "track-16-0"
ADAPTIVE = (
    "adaptive",
    "progressive",
    "entropy",
    "uncertain",
    "depth",
    "allocation",
    "stop",
    "gain",
    "joint",
    "bounded",
)
CONTROLS = ("drawn", "drawn-adaptive", "half", "three-quarters", "even", "split")
POOLED = {"even", "split", "gain", "joint", "bounded"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fixed(task):
    caps = [2, 16] if WIDTHS[task] == 4 else [2, 4, 8, 16, 32]
    return [
        f"{prefix}{rule}-{width}-{depth}"
        for width in caps
        for rule in ("track", "reg", "uct04", "uct14", "puct04", "puct125")
        for depth in (0, 2, 4, 8)
        for prefix in ("", "mean-")
    ]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources(paths):
    hasher = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(ROOT).as_posix()
        hasher.update(f"{digest(path.read_bytes())}  {relative}\n".encode())
    return hasher.hexdigest()


def registration(salts):
    require(
        set(salts) == set(PANELS) and len(set(salts.values())) == len(PANELS),
        "invalid seed set",
    )
    for salt in salts.values():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "invalid salt")
    envs = ROOT / "crates" / "envs"
    return {
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {key: digest(salt.encode()) for key, salt in salts.items()},
        "sources": sources(
            [
                ROOT / "Cargo.toml",
                ROOT / "Cargo.lock",
                envs / "Cargo.toml",
                *(ROOT / "src").rglob("*.rs"),
                *(envs / "src").rglob("*.rs"),
                *(HERE / "src").glob("*.rs"),
                HERE / "build.py",
                HERE / "plan.py",
                HERE / "collect.py",
            ]
        ),
    }


def read_salts(path, check_source=False):
    salts = json.loads(path.read_text())
    registered = json.loads((HERE / "registration.json").read_text())
    current = registration(salts)
    for key in (
        ("protocol", "seed_sha256", "sources")
        if check_source
        else ("protocol", "seed_sha256")
    ):
        require(current[key] == registered[key], f"changed {key}")
    require(
        len({row[2] for panel in PANELS for row in jobs(salts, panel)}) == 1088,
        "overlapping seeds",
    )
    return salts


def jobs(salts, panel):
    for i in range(PANELS[panel]):
        for task in WIDTHS:
            if task == "lake8" and (not panel.startswith("blind-") or i >= 32):
                continue
            key = f"{salts[panel]}:{task}:{i}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
            yield task, i, seed
