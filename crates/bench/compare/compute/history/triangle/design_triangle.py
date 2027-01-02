"""Commit independent stopping times and transfer previous fixed readout ranks."""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAG = HERE.parent / "lag"
PRIOR = HERE.parent / "instant/development.tsv"
sys.path.insert(1, str(LAG))
import design_lag as d
from design_lag import TASKS, require

N = 224
STOPS = ("early", "late")
ONLINE = ("Triangle", "Copy", "Mean")
FIXED = ("U", *d.RULES[1:-1], "Last")
ARMS = (*FIXED, *ONLINE, *d.TABLES)
PAIRS = (
    *(("Triangle", b) for b in ("U", "Best", "Point", "Last", "Mean")),
    *(("Copy", b) for b in ("Triangle", "U", "Best")),
)


def ranks():
    with PRIOR.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    fixed = {}
    for task in TASKS:
        for horizon, end in zip(STOPS, d.BUDGETS, strict=True):
            [old] = [r for r in rows if r["task"] == task and int(r["updates"]) == end]
            means = [float(old["H14_H_" + key]) for key in d.RULES]
            fixed[task, horizon] = {
                "Point": FIXED[d.choose(means, range(7, 16))],
                "Best": FIXED[d.choose(means, range(16))],
            }
    return fixed


def ends(seed, draw=d.e.data.draw):
    def sample(lower, n, counter):
        full = 1 << 53
        while True:
            k = int(draw(seed, counter) * full)
            if k < full - full % n:
                return lower + k % n
            counter += 2

    return [sample(252, 84, 0), sample(504, 168, 1)]


def jobs():
    seedfile = HERE / "screen.seeds"
    require(
        (HERE / "seeds.sha256").read_text() == f"screen {d.digest(seedfile)}\n",
        "seed commitment",
    )
    bases = json.loads(seedfile.read_text())
    require(set(bases) == set(TASKS), "seed tasks")
    seen = set()
    for task in TASKS:
        require(len(bases[task]) == 5, "seed roles")
        for base in bases[task]:
            require(
                type(base) is int
                and 2**55 <= base < 2**61
                and base % 4096 == 0
                and base not in seen,
                "base range or collision",
            )
            seen.add(base)
        for i in range(1, N + 1):
            seeds = [base + i for base in bases[task]]
            yield (
                task,
                i,
                {
                    "seeds": seeds[:4],
                    "ends": ends(seeds[-1]),
                    "throughput": task == "throughput",
                    "witness": i == 1,
                    "rotation": (i - 1) % 3,
                    "blind": False,
                },
            )
