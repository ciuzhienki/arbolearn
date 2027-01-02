"""Committed case permutations and balanced schedules for a resident inference trial."""

import hashlib
import itertools
from dataclasses import dataclass

MODES = ("host", "eager", "capture", "queue")
BUDGETS = (32, 128)
SHAPES = (1, 32)
CONTRASTS = (("queue", "capture"), ("capture", "eager"), ("queue", "host"))
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
BASE = 128
LIMIT = 256
JOBS = ("audit", *(f"part{i}" for i in range(8)))


@dataclass(frozen=True)
class Request:
    mode: str
    budget: int
    start: int
    n: int
    phase: str

    @property
    def audit(self):
        return self.phase == "audit"

    @property
    def cell(self):
        return self.mode, self.budget, self.start, self.n

    @property
    def name(self):
        return "-".join(map(str, (self.phase, *self.cell)))

    def line(self):
        return " ".join(map(str, (self.name, *self.cell, str(self.audit).lower())))


def commands(requests):
    return "".join(req.line() + "\n" for req in requests).encode("ascii")


def digest(item):
    return hashlib.sha256(item).hexdigest()


def committed(keys):
    if (
        len(keys) != 2
        or len(set(keys)) != 2
        or any(len(k) != 64 or bytes.fromhex(k).hex() != k for k in keys)
    ):
        raise ValueError("expected two distinct 256-bit ordering keys")
    return [digest(bytes.fromhex(k)) for k in keys]


def permute(key, domain, items):
    prefix = bytes.fromhex(key) + domain.encode("ascii") + b"\0"
    return sorted(items, key=lambda v: digest(prefix + str(v).encode("ascii")))


def requests(job, keys):
    cases = [
        (b, start, n)
        for b, n in itertools.product(BUDGETS, SHAPES)
        for start in range(BASE, LIMIT, n)
    ]
    if job == "audit":
        return [Request(m, *case, job) for case in cases for m in MODES]
    index = JOBS.index(job) - 1
    key = keys[index // 4]
    warm = [(b, BASE, n) for b, n in itertools.product(BUDGETS, SHAPES)]
    out = []
    for phase, group in (("warm", warm), ("time", cases)):
        for cell in permute(key, f"{job}/{phase}", group):
            modes = permute(key, f"{phase}/{cell}", MODES)
            out.extend(Request(modes[j], *cell, phase) for j in ROWS[index % 4])
    return out
