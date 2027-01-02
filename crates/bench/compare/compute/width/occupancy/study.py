"""Shared panel and graph definitions for complete policy deployment."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent))
import oracle

BOARDS, WORD, Stream = oracle.BOARDS, oracle.WORD, oracle.Stream

sys.path.pop(0)
PANELS = {"dev": 64, "validation": 64, "blind-a": 512, "blind-b": 512}
TRAIN = ("dev", "validation")
BUDGETS = (8, 16)
TASKS = ("lake", "cliff", "stock", "lake8", "shift")
ORIGIN = {"lake8": "lake", "shift": "stock"}
WIDTH = {"lake": 4, "lake8": 4, "cliff": 4, "stock": 24, "shift": 24}
STATES = {"lake": 11, "lake8": 53, "cliff": 37, "stock": 24, "shift": 24}
SEVERE = {"lake": 0.02, "lake8": 0.002, "cliff": 5.0, "stock": 0.05, "shift": 0.05}
BOUND = {"lake": 0.069, "lake8": 0.0065, "cliff": 340.0, "stock": 15.7, "shift": 15.7}
NAMES = (
    "uniform",
    "joint",
    "visits",
    "gap",
    "floor",
    "balanced",
    "random",
    "play",
    "tuned",
    "direct",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seeds(path):
    salts = json.loads(path.read_text())
    expected = json.loads((HERE / "commitments.json").read_text())
    require(
        set(salts) == set(PANELS)
        and len(set(salts.values())) == 4
        and {k: digest(v.encode("ascii")) for k, v in salts.items()} == expected,
        "seed commitments",
    )
    seen = set()
    for panel in PANELS:
        for _, _, _, seed in jobs(panel, salts):
            require(seed not in seen, "duplicate seed")
            seen.add(seed)
    return salts


def jobs(panel, salts):
    result = []
    for task in TASKS[:3] if panel in TRAIN else TASKS:
        for i in range(PANELS[panel]):
            seed = int(digest(f"occupancy:{salts[panel]}:{task}:{i}".encode())[:16], 16)
            result.append((panel, task, i, seed))
    return sorted(result, key=lambda row: digest(f"order:{row[-1]}".encode()))


def configs(task):
    caps = [2, 16] if WIDTH[task] == 4 else [2, 4, 8, 16]
    return [f"{rule}-{w}-{h}" for w in caps for h in (0, 2) for rule in ("t", "p")]


def fields(task, selection):
    if not selection:
        return ["-"] * 4
    return [
        selection[ORIGIN.get(task, task), b, a]
        for b in BUDGETS
        for a in ("uniform", "joint")
    ]


def order(task, seed, selection):
    plans = []
    for b in BUDGETS:
        if selection:
            for name in NAMES:
                plan = selection[
                    ORIGIN.get(task, task), b, "joint" if name == "tuned" else "uniform"
                ]
                plans.append(
                    (b, name, {"direct": "-", "play": "t-16-0"}.get(name, plan))
                )
        else:
            plans.extend((b, a, c) for c in configs(task) for a in ("uniform", "joint"))
    Stream(((seed << 29) | (seed >> 35)) & WORD).shuffle(plans)
    return [(0, "zero", "-"), (0, "pooled", "-"), *plans]


def allocate(name, b, d, g, seed):
    n = len(d)
    if not b or name in ("uniform", "play"):
        return (b,) * n
    priority = {"gap": g, "floor": g, "random": [0] * n, "visits": d}.get(name)
    if priority is None:
        priority = [x * y for x, y in zip(d, g, strict=True)]
    order = list(range(n))
    Stream(WORD ^ seed).shuffle(order)
    order.sort(key=lambda i: -priority[i])
    base = b // 2 if name in ("floor", "balanced") else 0
    quotas = [base] * n
    for pos, i in enumerate(order):
        quotas[i] += max(0, min(32 - base, n * (b - base) - pos * (32 - base)))
    require(sum(quotas) == b * n, "budget error")
    return tuple(quotas)
