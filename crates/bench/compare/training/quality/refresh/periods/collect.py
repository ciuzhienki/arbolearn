"""Collect fixed checkpoints from sustained period-7 and period-14 fits."""

import argparse
import hashlib
import json
import lzma
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PANELS = ((2877000, 2987000), (3077000, 3187000))
CHECKS = (0, 14, 252, 504, 756, 1008, 1024)


def cases():
    for first, init in PANELS:
        for i in range(1, 25):
            for task in ("cliff", "lake", "inventory"):
                for method in ("dqn", "double"):
                    for sync in (7, 14):
                        yield (
                            {
                                "task": task,
                                "method": method,
                                "engine": "burn",
                                "boundary": "fit",
                                "inference": "resident",
                                "seed": first + i,
                                "batch": 128,
                                "hidden": 127,
                                "gamma": 0.95,
                                "rate": 0.004,
                                "steps": 1024,
                                "sync": sync,
                            },
                            init + i,
                        )


def retain(raw, case):
    spec, model = case
    row = json.loads(raw)
    if row["spec"] != spec or row["model_seed"] != model:
        raise ValueError("worker changed input")
    steps = [*range(0, 1025, spec["sync"]), 1024]
    if [p["step"] for p in row["observed"]] != steps:
        raise ValueError("incorrect copy schedule")
    if [p["step"] for p in row["omitted"]] != steps[2:]:
        raise ValueError("incorrect fork schedule")
    losses = row["losses"]
    if len(losses) != 1024 or not all(math.isfinite(v) and v >= 0 for v in losses):
        raise ValueError("incorrect training loss")
    row["losses"] = losses[:7]
    row["sha256"] = hashlib.sha256(raw).hexdigest()
    row["observed"] = [p for p in row["observed"] if p["step"] in CHECKS]
    row["omitted"] = row["omitted"][:1] if spec["sync"] == 7 else []
    return (
        json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("file", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    program = args.program.resolve(strict=True)
    env = dict(
        os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )

    def train(case):
        spec, model = case
        cmd = [program, "--refresh", str(model), json.dumps(spec)]
        return retain(subprocess.check_output(cmd, env=env), case)

    with (
        ThreadPoolExecutor(args.jobs) as pool,
        lzma.open(args.file, "xt", encoding="ascii", newline="\n") as out,
    ):
        out.writelines(pool.map(train, cases()))


if __name__ == "__main__":
    main()
