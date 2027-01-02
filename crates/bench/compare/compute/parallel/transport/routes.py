"""Construct the six-way schedule and check the complete service transcript."""

import gzip
import json
import sys
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

import cost

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "resident"))
import check
import order
import review as base
import study as s
from study import require

ROWS = tuple(tuple((j + i) % 6 for j in (0, 1, 5, 2, 4, 3)) for i in range(6))
CELLS = tuple(
    (b, i, n) for b in (32, 128) for n in (1, 32) for i in range(0, 128, max(n, 4))
)
JOBS = ("audit", *(f"part{i}" for i in range(12)))


def placement(job, cpus):
    if job == "audit":
        return [cpus[0]]
    pair, slot = divmod(JOBS.index(job) - 1, 2)
    if (pair in cost.ONE_FIRST) == (slot == 0):
        return [cpus[pair % 2]]
    return sorted(cpus)


def requests(job, key):
    if job == "audit":
        return [order.Request(m, *cell, "audit") for cell in CELLS for m in cost.MODES]
    pair = (JOBS.index(job) - 1) // 2
    result = []
    for phase in ("warm", "time"):
        cells = [c for c in CELLS if phase == "time" or c[1] in (0, 64)]
        for cell in order.permute(key, f"transport/{pair}/{phase}", cells):
            modes = order.permute(key, f"transport/{phase}/{cell}", cost.MODES)
            for i in ROWS[pair]:
                result.append(order.Request(modes[i], *cell, phase))
    return result


def ready(obj):
    require(type(obj["roots"]) is int and obj["roots"] == 128, "panel length")
    # Adapt only the previously checked panel length to the parent clock validator.
    check.ready({**obj, "roots": order.LIMIT})
    return obj


def verify(row, req, positions, labels, expected):
    require(row["mode"] == req.mode and req.mode in cost.MODES, "incorrect route")
    if req.mode not in ("bridge", "replay"):
        return check.verify(row, req, positions, labels, expected)
    # Reuse host trace checks while preserving each specialized route's name and audit key.
    proxy = SimpleNamespace(
        mode="host",
        name=req.name,
        n=req.n,
        start=req.start,
        budget=req.budget,
        audit=req.audit,
        cell=req.cell,
    )
    info = check.verify({**row, "mode": "host"}, proxy, positions, labels, expected)
    if req.audit:
        expected[req.cell] = row
    return {**info, "mode": req.mode}


def read(folder, reqs, positions, labels, expected):
    require(
        {p.name for p in folder.iterdir()}
        == {"run.json", "gpu.csv", "cpu.txt", "replies.jsonl.gz"},
        "service files",
    )
    meta = s.read(folder / "run.json")
    require(
        meta["exit"] == 0
        and meta["sensor"] in (0, -15)
        and meta["commands"] == order.digest(order.commands(reqs))
        and check.natural(meta["started"])
        and check.natural(meta["elapsed_ns"]),
        "status or schedule",
    )
    records = []
    with gzip.open(folder / "replies.jsonl.gz") as stream:
        setup = ready(json.loads(next(stream, b""), object_pairs_hook=check.unique))
        for wanted, raw in zip_longest(reqs, stream):
            require(wanted is not None and raw is not None, "incomplete service")
            row = json.loads(raw, object_pairs_hook=check.unique)
            item = verify(row, wanted, positions, labels, expected)
            records.append({**item, "phase": wanted.phase})
    require(
        setup["setup_ns"] + sum(r["ns"] for r in records) <= meta["elapsed_ns"],
        "invalid elapsed time",
    )
    usage = base.resources(folder, meta, setup, records, folder.name)
    return usage, setup, records, meta


def storage(expected):
    gpu = {k: v for k, v in expected.items() if v["mode"] not in cost.CPU}
    check.storage(gpu)
