"""Separate CPU weight drift from a different workload or a different choice."""
# usage: python3 -BS portable.py ROOT TIMINGS WORKER DESTINATION

import argparse
import math
import struct
from pathlib import Path

from assess import invoke, outcomes
from effects import require
from seal import batches, verify
from timing import read


def floats(raw):
    result = struct.unpack(f"<{len(raw) // 8}d", raw)
    require(all(map(math.isfinite, result)), "nonfinite parameter")
    return result


def compare(base, recorded, worker, out):
    rows, _ = verify(base, worker)
    names = [r.split()[1:] for r in (base / "fit/jobs").read_text().splitlines()]
    index = {tuple(name): i for i, name in enumerate(names)}
    require(len(index) == len(rows), "ambiguous model")
    replay = {}
    counts = list(read(base / "fit/cost"))
    for row, (work, _) in zip(
        (recorded / "jobs").read_text().splitlines(),
        read(recorded / "cost"),
        strict=True,
    ):
        ident, *key = row.split()
        job = index[tuple(key)]
        require(work == counts[job][0], (job, "work changed"))
        raw = (recorded / f"models/{ident}.bin").read_bytes()
        require(replay.setdefault(job, raw) == raw, (job, "unstable"))
    out.mkdir()
    models = out / "models"
    models.mkdir()
    changed = set()
    maximum = 0.0
    for job, name, *_ in rows:
        original = (base / f"fit/models/{job}.bin").read_bytes()
        require((job in replay) == (name not in ("Prior", "Power")), "model coverage")
        raw = replay.get(job, original)
        if raw != original:
            changed.add(job)
            maximum = max(
                maximum,
                *(
                    abs(x - y)
                    for x, y in zip(floats(original), floats(raw), strict=True)
                ),
            )
        (models / f"{job}.bin").write_bytes(raw)
    print("fits changed total max", len(changed), len(replay), maximum)
    for stage in ("a", "b"):
        files = batches(base / "games", stage, 8)
        invoke(worker, "score", models, files, out / stage, rows)
        old = outcomes(base / "results" / stage, rows, files)
        new = outcomes(out / stage, rows, files)
        observations = decisions = scores = 0
        maximum = 0.0
        for (job, pos, before), (other, next_pos, after) in zip(old, new, strict=True):
            require((job, pos) == (other, next_pos), "mispaired decision")
            if job[0] not in replay:
                require(before == after, "control changed")
                continue
            observations += 1
            decisions += before[4:] != after[4:]
            scores += before[:4] != after[:4]
            maximum = max(
                maximum,
                *(abs(x - y) for x, y in zip(before[:4], after[:4], strict=True)),
            )
        print(
            stage,
            "positions decisions scores max",
            observations,
            decisions,
            scores,
            maximum,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "recorded", "worker", "out"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    compare(**vars(args))
