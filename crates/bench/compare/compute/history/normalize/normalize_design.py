"""Frozen recipes, seed roles and paired schedule for the CPU screen."""

import csv
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent
LAG = HISTORY / "lag"
PRIOR = HISTORY / "instant/development.tsv"
sys.path.insert(1, str(HISTORY / "triangle"))
from design_triangle import TASKS, d, ends, require

N = 64
ARMS = ("M1", "N1", "M14", "N14", "MD", "ND", "Default")
ALL = (*ARMS, "U")
STOPS = ("early", "late")
PERIODS = (1, 1, 14, 14, 14, 14, 100)
PAIRS = (
    *(("N1", b) for b in ALL if b != "N1"),
    ("N14", "M14"),
    ("MD", "M14"),
    ("ND", "N14"),
    ("N1-M1", "N14-M14"),
)


def transferred():
    with PRIOR.open() as f:
        cells = list(csv.DictReader(f, delimiter="\t"))
    require(
        {(r["task"], int(r["updates"])) for r in cells}
        == {(task, t) for task in TASKS for t in (336, 672)}
        and len(cells) == 4,
        "wrong prior cells",
    )
    means = {h: st.fmean(float(r[f"H{h}_H_read9"]) for r in cells) for h in (7, 14, 28)}
    require(
        [round(v, 6) for v in means.values()] == [0.550552, 0.551039, 0.550046],
        "prior returns",
    )
    require(max(means, key=means.get) == 14, "changed transferred period")
    return means


def schedule(offset):
    i = offset - 1
    sign = -1 if (i // 7) % 2 else 1
    return [(i + sign * j) % 7 for j in range(7)]


def jobs():
    transferred()
    path = HERE / "screen.seeds"
    require(
        (HERE / "seeds.sha256").read_text() == f"{d.digest(path)}  screen.seeds\n",
        "seed commitment",
    )
    bases = json.loads(path.read_text())
    require(set(bases) == set(TASKS), "unexpected tasks")
    seen = set()
    for task in TASKS:
        require(len(bases[task]) == 5, "seed roles")
        for base in bases[task]:
            require(
                type(base) is int
                and 2**55 <= base < 2**61
                and base % 4096 == 0
                and base not in seen,
                "invalid seed",
            )
            seen.add(base)
        for i in range(1, N + 1):
            *seeds, deadline = (base + i for base in bases[task])
            yield (
                task,
                i,
                {
                    "seeds": seeds,
                    "throughput": task == "throughput",
                    "order": schedule(i),
                    "ends": ends(deadline),
                    "witness": i == 1,
                },
            )
