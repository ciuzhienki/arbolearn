"""Derive a closed, deterministic schedule for the backup comparison."""

import gzip
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BACKUPS = ("Mean", "Pair", "Middle", "Mix")
CONTROLS = {"G": ("T16", "Q16", "T4"), "S": ("T16", "Q16", "T2")}
METHODS = {
    f: ("Z", *(f"{a}.{b}" for a, b in product(BACKUPS, roots)))
    for f, roots in CONTROLS.items()
}
BUDGETS = (64, 256)
SIZES = {"G": 192, "S": 24}
SHARDS = 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def opening(panel, reveal):
    keys = json.loads((HERE / "commitments.json").read_text())
    require(len(set(keys.values())) == len(keys) == 4, "commitments")
    salt = bytes.fromhex(reveal)
    require(len(salt) == 16 and keys.get(panel) == sha(salt), "panel opening")
    return salt


def number(salt, key):
    return int.from_bytes(hashlib.sha256(salt + key.encode()).digest()[:8], "little")


@dataclass(frozen=True, slots=True)
class Job:
    slot: int
    seed: int
    prior: int
    rich: int
    budget: int
    method: str

    def fields(self):
        return (self.slot, self.seed, self.prior, self.rich, self.budget, self.method)


@dataclass(frozen=True, slots=True)
class Unit:
    family: str
    index: int
    salt: bytes

    @property
    def slots(self):
        return range(1 if self.family == "G" else 8)

    @property
    def origin(self):
        return f"{self.family}/{self.index}"

    @property
    def seed(self):
        return number(self.salt, self.origin)

    def jobs(self):
        for slot in self.slots:
            prefix = f"{self.origin}/{slot}"
            seed = number(self.salt, prefix)
            for p, r, b in product((0, 1), (0, 1), BUDGETS):
                key = f"{prefix}/{p}/{r}/{b}/"
                order = sorted(
                    METHODS[self.family], key=lambda m: (number(self.salt, key + m), m)
                )
                for m in order:
                    yield Job(slot, seed, p, r, b, m)

    def commands(self):
        yield f"begin {self.family} {self.index} {self.seed}"
        for j in self.jobs():
            yield "play " + " ".join(map(str, j.fields()))
        yield "score"


def units(salt, families, shard):
    require(0 <= shard < SHARDS and families in ("G", "S", "GS"), "shard")
    for f in families:
        for i in range(shard, SIZES[f], SHARDS):
            yield Unit(f, i, salt)


def script(batch):
    return "".join(line + "\n" for u in batch for line in u.commands()).encode("ascii")


def collect(worker, panel, salt, families, destination, threads):
    """Recreate raw decisions. Capture the complete return before installing a shard."""
    require(1 <= threads <= SHARDS, "parallelism")
    destination.mkdir(parents=True, exist_ok=True)

    def run(i):
        contents = script(units(salt, families, i))
        result = subprocess.run(
            [worker], input=contents, stdout=subprocess.PIPE, check=True
        )
        with TemporaryDirectory(dir=destination) as work:
            path = Path(work) / "complete"
            path.write_bytes(gzip.compress(result.stdout, mtime=0))
            os.link(path, destination / f"{panel}-{i}.tsv.gz")

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, range(SHARDS)))
