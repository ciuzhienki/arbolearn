"""Fixed inputs, schedules, and application of the development choices."""

import hashlib
import math
import random
import struct
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
STOPS = (3072, 12288)
PANELS = {"develop": 24, "screen": 64}
TASKS = ("Lake", "Inventory")
ARMS = ("H1", "H100", "A", "A0", "Q", "C", "O", "Table")
REQUIRED = ("H1", "H100", "A", "A0", "C", "O")
RATES = (
    *((0.0001, 0.00046, 0.001, 0.004, 0.016),) * 4,
    *((0.0001, 0.001, 0.005, 0.03, 0.16),) * 2,
    (0.0001, 0.001, 0.01, 0.1, 1.0),
    (0.01, 0.03, 0.1, 0.3, 1.0),
)
FIXED = {"Af": ("A", 1, "L"), "Hf": ("H100", 2, "L")}
TOL = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def mean(xs):
    return math.fsum(xs) / len(xs)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tsv(rows):
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def signed(root, names):
    result = ""
    for name in sorted(names):
        p = root / name
        require(not p.is_symlink() and p.is_file(), f"record {name}")
        result += f"{digest(p.read_bytes())}  {name}\n"
    return result


def sources():
    names = ["commitment.sha256", "protocol.md"]
    names.extend(p.name for p in HERE.iterdir() if p.suffix in (".rs", ".py"))
    manifest = (HERE / "source.sha256").read_text()
    require(manifest == signed(HERE, names), "unexpected source file or digest")
    return digest(manifest.encode())


def reveal(panel, path):
    key = bytes.fromhex((path / f"{panel}.seed").read_text())
    proof = (HERE / "commitment.sha256").read_text().splitlines()
    require(
        len(key) == 32
        and len(proof) == 2
        and proof[list(PANELS).index(panel)] == f"{digest(key)}  {panel}",
        "seed commitment",
    )
    return key


def slots(task, state):
    if task:
        return min(5, 13 - state)
    return 4 if "SFFFFHFHFFFHHFFG"[state] in "SF" else 0


def dimension(task, arm):
    n, a = ((16, 4), (13, 5))[task]
    return n * a if arm == "Table" else (n + 1 + a) * 32 + a


def pack(xs):
    return struct.pack(f"<{len(xs)}f", *xs)


@dataclass
class Case:
    task: int
    seed: int
    menu: list
    weights: bytes
    events: bytes
    jobs: list

    def encode(self):
        data = bytearray([self.task, self.seed, len(self.jobs)])
        for row in self.menu:
            data.extend([len(row), *row])
        data.extend(self.weights)
        data.extend(self.events)
        for arm, rate in self.jobs:
            data.extend(struct.pack("<BBf", arm, rate, RATES[arm][rate]))
        return data


def case(task, seed, key, selected):
    def rng(name):
        return random.Random(int(digest(key + bytes([task, seed]) + name.encode()), 16))

    n, actions = ((16, 4), (13, 5))[task]
    layout = rng("legal")
    menu = [list(range(slots(task, s))) for s in range(n)]
    for row in menu:
        layout.shuffle(row)
    features = rng("features")
    x = [
        1.0 if i == j else features.uniform(-0.125, 0.125)
        for i in range(n)
        for j in range(n)
    ]
    init = rng("initial")
    for left, right in ((n, 32), (32, actions)):
        bound = math.sqrt(6.0 / (left + right))
        x.extend(init.uniform(-bound, bound) for _ in range(left * right))
        x.extend([0.0] * right)
    explore, move, noise = (rng(k) for k in ("epsilon", "action", "outcome"))
    events = bytearray()
    for i in range(STOPS[1]):
        # Every legal menu size divides 60. Consume a ticket even on greedy steps.
        pick = move.randrange(60)
        events.append(
            pick if explore.randrange(30710) < 30710 - 9 * min(i, 3071) else 255
        )
        events.append(noise.randrange(20 if task else 3))
    if selected is None:
        jobs = [(a, k) for a in range(len(ARMS)) for k in range(5)]
    else:
        choices = [*selected[task].values(), *FIXED.values()]
        jobs = sorted({(ARMS.index(a), k) for a, k, _ in choices})
    rng("order").shuffle(jobs)
    return Case(task, seed, menu, pack(x), bytes(events), jobs)


def cases(key, panel, selected):
    require((panel == "develop") == (selected is None), "selection phase")
    return [
        case(t, i, key, selected) for i in range(1, PANELS[panel] + 1) for t in range(2)
    ]
