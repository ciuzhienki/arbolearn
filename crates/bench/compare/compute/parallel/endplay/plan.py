"""Frozen, paired endgame requests. Build every schedule from checked stage inputs."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .training.source import require
else:
    from training.source import require

HERE = Path(__file__).resolve().parent
SIZE = {"dev-a": 128, "dev-b": 128, "validation": 512, "blind": 2048}
BUDGETS = (32, 128)
TREES = tuple(f"{s}{k}" for s in "TRUVPQM" for k in (16, 4)) + ("W16",)
FLAT = ("F4", "F8")
POSTERIOR = ("K25", "K1")
CLASSES = {"tree": TREES, "flat": FLAT, "posterior": POSTERIOR}
ALL = TREES + FLAT + POSTERIOR


def binding(stage, secret):
    require(stage in SIZE, "unknown panel")
    require(re.fullmatch("[0-9a-f]{64}", secret), "expected 32 random bytes")
    return f"endplay/1/{stage}/{secret}".encode("ascii")


def seeds(stage, secret):
    text = binding(stage, secret)
    locks = json.loads((HERE / "commitments.json").read_bytes())
    require(hashlib.sha256(text).hexdigest() == locks[stage], "wrong stage commitment")

    def draw(domain):
        bits = hashlib.sha256(text + domain).digest()[:8]
        return int.from_bytes(bits, "big") or 1

    return draw(b"/boards"), draw(b"/play")


@dataclass(frozen=True)
class Request:
    tag: str
    name: str
    budget: int
    cap: int
    start: int
    n: int
    seed: int
    audit: bool

    @property
    def key(self):
        return f"{self.tag}-{self.name}-{self.budget}-{self.cap}-{self.start}-{self.n}"

    @property
    def command(self):
        fields = (
            self.key,
            self.name,
            self.budget,
            self.cap,
            self.start,
            self.n,
            self.seed,
            str(self.audit).lower(),
        )
        return " ".join(map(str, fields))


def make(tag, name, budget, start, n, seed):
    active = budget if name in FLAT + POSTERIOR else 128 if name == "A" else 1
    return Request(tag, name, budget, active, start, n, seed, tag == "audit")


def forward():
    return [make("check", "X", 0, 0, 2, 0)]


def shapes(seed):
    requests = []
    for n in (1, 4):
        for start in range(0, 4, n):
            requests.append(make("raw", "X", 0, start, n, seed))
            requests.append(make("audit", "Z", 0, start, n, seed))
            for cap in (1, 8, 128):
                requests.append(Request("audit", "A", 0, cap, start, n, seed, True))
            for budget in BUDGETS:
                requests.append(make("audit", "T16", budget, start, n, seed))
                for name in FLAT + POSTERIOR:
                    for cap in (1, 8, budget):
                        requests.append(
                            Request("audit", name, budget, cap, start, n, seed, True)
                        )
    return requests


def cells(stage, selected):
    if stage == "dev-a":
        return [(n, 0) for n in ("Z", "A")] + [
            (name, b) for b in BUDGETS for name in ALL
        ]
    lineup = [("Z", 0), ("A", 0), ("D", 0)]
    for b in BUDGETS:
        choices = selected[str(b)]
        for field, available in CLASSES.items():
            require(choices[field] in available, "unknown winner")
        names = ("T16", "M16", choices["tree"], choices["flat"], choices["posterior"])
        lineup.extend((name, b) for name in dict.fromkeys(names))
    return lineup


def schedule(stage, seed, selected=None):
    count = SIZE[stage]
    specs = cells(stage, selected)
    result = []
    if stage == "dev-a":
        for offset in range(0, count, 32):
            for name, b in specs:
                result.append(make("audit", name, b, offset, 32, seed))
        return result
    for n, total in ((32, count), (1, count // 8)):
        for block, start in enumerate(range(0, total, n)):

            def priority(cell, n=n, block=block):
                name, b = cell
                key = f"{seed}/{n}/{block}/{name}/{b}".encode("ascii")
                return hashlib.sha256(key).digest()

            forward_order = sorted(specs, key=priority)
            for tag, order in (
                ("audit", specs),
                ("first", forward_order),
                ("second", reversed(forward_order)),
            ):
                for name, b in order:
                    result.append(make(tag, name, b, start, n, seed))
    return result


def legal_labels(count):
    return [make("truth", "L", 0, 0, count, 0)]
