"""Record and verify the inputs fixed before starting either new panel."""
# usage: python3 -BS seal.py ROOT WORKER [--verify]

import argparse
import json
import sys
from pathlib import Path

from effects import require

HERE = Path(__file__).resolve().parent
LEARN = HERE.parent
ROOT = LEARN.parents[8]
sys.path.insert(0, str(LEARN))

from jobs import (
    ALL,
    CAP,
    PRIMARY,
    SAME,
    audit_costs,
    inputs,
    key,
    save,
    schedule,
    sha,
)

SOURCES = (
    "jobs.py",
    "smoke.py",
    "reference.py",
    "compile.py",
    "floats.py",
    "games/assessment.md",
    "games/costs.md",
    "games/timing.py",
    "games/service.py",
    "games/learning.md",
    "games/panels.md",
    "games/revision.md",
    "games/material.py",
    "games/harvest.py",
    "games/features.py",
    "games/history.sha256",
    "games/effects.py",
    "games/assess.py",
    "games/independent.py",
    "games/seal.py",
    "precision-plan.md",
    "comparators.md",
)


def batches(root, stage, count):
    files = [root / stage / f"panel-{k:02}.bin" for k in range(count)]
    require(
        files == sorted((root / stage).glob("panel-*.bin")),
        (stage, "unexpected panels"),
    )
    return files


def configuration(base, worker):
    root = base / "games"
    locks = json.loads((base / "select/locks.json").read_text())
    require(set(locks) == {"1", "2"}, "temperatures")
    for pool in locks.values():
        for member, names in zip(pool, (PRIMARY, CAP, ALL, SAME), strict=True):
            require(member in names, (member, "bad selector"))

    paths = batches(root, "legacy", 7) + batches(root, "fit", 16)
    for stage in ["legacy", "fit"]:
        paths.extend([root / stage / "moves.sha256", root / stage / "control.json"])
    require(
        (root / "legacy/control.json").read_bytes()
        == (root / "fit/control.json").read_bytes(),
        "controls",
    )
    for stage in ("dev", "select", "fit"):
        folder = base / stage
        paths.extend(folder / name for name in ["jobs", "cost", "weights.sha256"])
        if stage != "fit":
            paths.extend(
                folder / name for name in ["next.json", "means.json", "evaluation"]
            )
    paths.append(base / "select/locks.json")
    for stage in ["smoke", "dev", "select", "time", "cost", "a", "b"]:
        key(stage, base / (stage + ".seed"))
    rows = schedule("fit", key("time", base / "time.seed"), root, base / "select")
    out = base / "fit"
    require((out / "jobs").read_bytes() == inputs(rows), "fit schedule")
    receipt = "".join(
        f"{sha(out / f'models/{k}.bin')}  models/{k}.bin\n" for k, *_ in rows
    )
    require(receipt == (out / "weights.sha256").read_text(), "weights")
    audit_costs(rows, paths[:23], out / "cost")
    source = worker.parent / "sources.sha256"
    for row in source.read_text().splitlines():
        expected, path = row.split("  ")
        require(sha(ROOT / path) == expected, (path, "build inputs"))
    record = {
        "inputs": {str(p.relative_to(base)): sha(p) for p in paths},
        "sources": {p: sha(LEARN / p) for p in SOURCES},
        "worker": sha(worker),
        "build": sha(source),
    }
    return rows, locks, record


def verify(base, worker):
    rows, locks, record = configuration(base, worker)
    path = base / "sealed.json"
    require(record == json.loads(path.read_text()), "changed study")
    print("seal", sha(path))
    return rows, locks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("worker", type=Path)
    cli.add_argument("--verify", action="store_true")
    opt = cli.parse_args()
    if not opt.verify:
        for panel in ("a", "b"):
            game = opt.base / "games"
            require(
                not (game / panel).exists()
                and not any((game / "raw").glob(panel + "-*")),
                "panel exists",
            )
        _, _, sealed = configuration(opt.base, opt.worker)
        save(opt.base / "sealed.json", sealed)
    verify(opt.base, opt.worker)
