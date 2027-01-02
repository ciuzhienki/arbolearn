"""Commitments, independent clocks, matched selection, and two stopping criteria."""

import hashlib
import math
from pathlib import Path
from statistics import median

import build

HERE = Path(__file__).resolve().parent
ARMS = ("Y", "SGD", "Momentum", "H1", "H50", "H100", "Soft")
PHASES = ("development", "validation")
CELLS = ("early", "late", "shift")
READS = "LME"
TARGETS = ("ordinary", "protected")
ROLES = ("early", "late", "tape", "order", "init", "panel", "queue")
N = 8
TOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean(values):
    items = list(values)
    return math.fsum(items) / len(items)


def checks():
    files = [
        HERE / f
        for f in (
            "protocol.md",
            "witness.md",
            "revisions.md",
            "source.sha256",
            "seeds.sha256",
            "worker.sha256",
        )
    ]
    files += sorted(HERE.glob("*.py"))
    files += [build.SYSTEM / "replay.py"]
    return "".join(
        f"{build.digest(f.read_bytes())}  {f.relative_to(build.stage.ROOT)}\n"
        for f in files
    )


def verify():
    require(
        build.source() == (HERE / "source.sha256").read_text(), "build source changed"
    )
    require(checks() == (HERE / "lock.sha256").read_text(), "review source changed")


def draw(seed, count):
    for i in range(128):
        n = int.from_bytes(
            hashlib.sha256(seed.to_bytes(8, "big") + bytes([i])).digest(), "big"
        )
        if n < 2**256 - 2**256 % count:
            return n % count
    raise ValueError("exhausted random clock")


def roles(root, phase, seen):
    require(len(root) == 32 and phase in PHASES, "invalid phase root")
    for i in range(N):
        seeds = []
        for role in ROLES:
            word = int.from_bytes(
                hashlib.sha256(root + f"/braking/{phase}/{i}/{role}".encode()).digest()[
                    :8
                ],
                "big",
            )
            require(word not in seen, "duplicate role seed")
            seen.add(word)
            seeds.append(word)
        seeds[0] = 252 + draw(seeds[0], 84)
        seeds[1] = 504 + draw(seeds[1], 168)
        yield seeds


def reveal(keys, phase):
    raw = keys.joinpath(phase + ".seeds").read_bytes()
    root = bytes.fromhex(raw.decode().strip())
    require(raw == (root.hex() + "\n").encode(), "unexpected seed format")
    entries = dict(
        reversed(line.split())
        for line in (HERE / "seeds.sha256").read_text().splitlines()
    )
    require(
        build.digest(raw) == entries[phase + ".seeds"], "root does not match commitment"
    )
    return root


def trials(selected, queue):
    if selected is None:
        fits = [f"{arm}:{i}:{READS}" for arm in ARMS for i in range(4)]
    else:
        unique = sorted({(arm, index) for arm, index, _ in selected.values()})
        fits = [f"{arm}:{i}:{READS}" for arm, i in unique]
    return sorted(
        fits,
        key=lambda name: hashlib.sha256(
            queue.to_bytes(8, "big") + name.encode()
        ).digest(),
    )


def rate(key):
    arm, i, _ = key
    if arm in ("Y", "SGD", "Momentum"):
        return (0.01, 0.03, 0.1, 0.3)[i]
    return (0.001, 0.002, 0.004, 0.008)[i]


def average(key, runs, target="ordinary"):
    return mean(
        run["scores"][key, cell, target]["return"] for run in runs for cell in CELLS
    )


def selection(runs):
    present = set.intersection(*(set(run["cost"]) for run in runs))
    eligible = {
        arm: [
            k for k in present if k[0] == arm and k[2] == ("M" if arm == "Y" else "L")
        ]
        for arm in ARMS
    }
    eligible["Average"] = [k for k in present if k[0] != "Y" and k[2] in "ME"]
    if not all(eligible.values()):
        return {}
    result = {}
    for name, group in eligible.items():
        values = {key: average(key, runs) for key in group}
        highest = max(values.values())
        near = [key for key in group if highest - values[key] <= TOL]
        result[name] = min(
            near, key=lambda k: (rate(k), ARMS.index(k[0]), READS.index(k[2]))
        )
    return result


def differences(runs, key, ref, cell, target):
    return [
        r["scores"][key, cell, target]["return"]
        - r["scores"][ref, cell, target]["return"]
        for r in runs
    ]


def gate(runs, selected, phase):
    if not selected or any(not set(selected.values()) <= set(r["cost"]) for r in runs):
        return {"status": "stop", "reason": "unavailable"}
    y = selected["Y"]
    baseline = {name: k for name, k in selected.items() if name != "Y"}
    pool = sorted(
        key
        for key in set.intersection(*(set(r["cost"]) for r in runs))
        if key[0] != "Y"
    )
    top = max(average(key, runs) for key in pool)
    result = {"controls": len(pool)}
    for target in TARGETS:
        result[target] = min(
            mean(differences(runs, y, key, cell, target))
            for cell in CELLS
            for key in baseline.values()
        )
    result["gain"] = average(y, runs) - top
    near = [k for k in pool if average(k, runs) >= average(y, runs) - 0.01]
    result["near"] = len(near)
    for cost in ("cost", "free"):
        result[cost + "_ratio"] = max(
            (median(r["cost"][y] / r[cost][k] for r in runs) for k in near),
            default=None,
        )
    passed = result["ordinary"] >= -0.025 and (
        phase == PHASES[0] or result["protected"] >= -0.025
    )
    gain = result["gain"] >= 0.01
    cost = bool(near) and result["gain"] >= -0.01 and result["free_ratio"] <= 0.9
    result["status"] = "pass" if passed and (gain or cost) else "stop"
    result["tolerance"] = int(passed)
    result["return_route"] = int(gain)
    result["cost_route"] = int(cost)
    return result
