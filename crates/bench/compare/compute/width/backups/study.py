"""Paired schedules and independent checks for the delivery task."""

import hashlib
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(WIDTH / "divisor"))
try:
    import decode
    from design import require
finally:
    sys.path.pop(0)

TASKS = "GDJR"
SIZES = {"dev": 48, "validation": 96, "a": 128, "b": 128}
BUDGETS = (32, 128)
CASES = tuple(product((0, 1), (0, 1), BUDGETS))
FAMILIES = {
    "tracking": ("T16", "T4"),
    "gumbel": ("G16",),
    "regularized": ("R16", "R4"),
    "uct": ("U16", "U4", "V16", "V4"),
    "puct": ("P16", "P4", "Q16", "Q4"),
}
FIXED = sum(FAMILIES.values(), ())
METHODS = (*FIXED, "M16", "M4", "W16", "W4", "A16", "Z")
LIMITED = ("MC", "TC")
SEVERE = {"G": 2, "D": 3, "J": 1639, "R": 28}
SHARDS = 2


def sha(data):
    return hashlib.sha256(data).hexdigest()


def number(salt, name):
    return int.from_bytes(hashlib.sha256(salt + name.encode()).digest()[:8], "little")


def salts(path, stage="b"):
    commitments = json.loads((HERE / "commitments.json").read_bytes())
    values = json.loads(path.read_bytes())
    require(stage in SIZES and set(commitments) == set(SIZES), "stage names")
    expected = list(SIZES)[: list(SIZES).index(stage) + 1]
    require(list(values) == expected, "release prefix")
    require(len(set(commitments.values())) == len(SIZES), "distinct commitments")
    for name in expected:
        salt = bytes.fromhex(values[name])
        require(len(salt) == 16 and sha(salt) == commitments[name], "stage salt")
        yield name, salt


@dataclass(frozen=True, slots=True)
class Unit:
    task: str
    index: int
    seed: int
    play: int
    salt: bytes
    repeats: int

    def jobs(self):
        for p, v, b in CASES:
            prefix = f"{self.task}/{self.index}/{p}/{v}/{b}/"
            names = METHODS + (LIMITED if b == 128 else ())
            for m in sorted(names, key=lambda s: (number(self.salt, prefix + s), s)):
                yield p, v, b, m


def plans(path, stage="b"):
    occupied, seeds = set(), set()
    for name, salt in salts(path, stage):
        shards = [[] for _ in range(SHARDS)]
        for i, task in product(range(SIZES[name]), TASKS):
            base = f"{task}/{i}"
            seed, repeats = number(salt, base), 0
            if task in "DR":
                key = decode.boxes.key if task == "D" else world
                while (task, key(seed)) in occupied:
                    repeats += 1
                    seed = number(salt, f"{base}/{repeats}")
                occupied.add((task, key(seed)))
            play = number(salt, base + "/play")
            require(seed != play and not {seed, play} & seeds, "duplicate key")
            seeds.update((seed, play))
            shards[i % SHARDS].append(Unit(task, i, seed, play, salt, repeats))
        for j, shard in enumerate(shards):
            yield f"{name}-{j}", shard


def script(units):
    lines = []
    for u in units:
        lines.append(f"unit {u.task} {u.index} {u.seed} {u.play}")
        lines.extend(" ".join(map(str, x)) for x in u.jobs())
        lines.append("end")
    return ("\n".join(lines) + "\n").encode("ascii")


def world(seed):
    rng = decode.schedule.Stream(seed)

    def draw(n):
        while True:
            hi, lo = divmod(rng.next() * n, 2**64)
            if lo >= (2**64) % n:
                return hi

    target = (*range(8, 21), *range(36, 49))[draw(26)]
    return target, tuple(draw(12) for _ in range(8))


def delivery(target, prices):
    """Fix each first action. Minimize cost forwards at each reachable total."""
    labels = {}
    for first in range(8):
        costs = {first: first * (first + prices[0])}
        for price in prices[1:]:
            next_costs = {}
            for sent, cost in costs.items():
                for extra in range(8):
                    bill = cost + extra**2 + extra * price
                    k = sent + extra
                    next_costs[k] = min(next_costs.get(k, bill), bill)
            costs = next_costs
        labels[first] = max(28 * min(k, target) - c for k, c in costs.items())
    return labels


def labels_and_prior(u, description, seen):
    if u.task == "R":
        target, prices = world(u.seed)
        identity = ("R", target, prices)
        require(identity not in seen, "repeated contract")
        seen.add(identity)
        labels = delivery(target, prices)
        row = ",".join(f"{a}:{v}" for a, v in labels.items())
        packed = ",".join(map(str, prices))
        require(description == f"R|{u.seed}|{target}|{packed}|{row}", "delivery labels")
        direct = tuple((t + 7) // 8 for t in (56 - target, target))
    else:
        labels = decode.validate_labels(u, description, seen)
        if u.task == "G":
            direct = decode.game_choices(description, labels, u.play)
        else:
            module = decode.boxes if u.task == "D" else decode.schedule
            direct = module.choices(u.seed, u.play)
    return labels, direct
