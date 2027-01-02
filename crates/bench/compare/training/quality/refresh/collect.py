"""Collect untimed CPU traces. The archive preserves each action value as f32."""

import argparse
import hashlib
import json
import lzma
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def cases(confirm=False):
    if confirm:
        pairs = [(2077000 + i, 2187000 + i) for i in range(1, 49)]
    else:
        pairs = [(i, i) for i in range(8501, 8507)]
        pairs.extend((1877000 + i, 1987000 + i) for i in range(1, 13))
    for seed, model in pairs:
        for method in ("dqn", "double"):
            spec = {
                "task": "cliff",
                "engine": "burn",
                "boundary": "fit",
                "inference": "resident",
                "method": method,
                "seed": seed,
                "batch": 128,
                "hidden": 127,
                "gamma": 0.95,
                "rate": 0.004,
                "sync": 7,
                "steps": 1024,
            }
            yield spec, model


def compact(run):
    for row in run["observed"] + run["omitted"]:
        values = row.pop("values")
        if len(values) != 37 or any(len(q) != 4 for q in values):
            raise ValueError("missing CliffWalking actions")
        flat = [x for state in values for x in state]
        raw = struct.pack("<148f", *flat)
        if list(struct.unpack("<148f", raw)) != flat:
            raise ValueError("action value requires more than f32")
        row["q_f32_le"] = raw.hex()
    return (
        json.dumps(run, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    )


def policies(line, case):
    # Verify the full trace before keeping only the decisions in the second panel.
    from training.quality.refresh.review import read_run

    main, forks = read_run(json.loads(line), case)
    spec, model = case

    def decisions(rows):
        return ["".join(map(str, r.actions)) for r in rows]

    return (
        json.dumps(
            {
                "spec": spec,
                "model_seed": model,
                "sha256": hashlib.sha256(line.encode()).hexdigest(),
                "observed": decisions(main),
                "omitted": decisions(forks),
            },
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("file", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--confirm", action="store_true")
    args = cli.parse_args()
    program = args.program.resolve(strict=True)
    env = dict(
        os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )

    def train(case):
        spec, model = case
        command = [program, "--refresh", str(model), json.dumps(spec)]
        row = json.loads(subprocess.check_output(command, env=env))
        if row["spec"] != spec or row["model_seed"] != model:
            raise ValueError("worker changed input")
        line = compact(row)
        return policies(line, case) if args.confirm else line

    with (
        ThreadPoolExecutor(args.jobs) as pool,
        lzma.open(args.file, "xt", encoding="ascii", newline="\n") as out,
    ):
        out.writelines(pool.map(train, cases(args.confirm)))


if __name__ == "__main__":
    main()
