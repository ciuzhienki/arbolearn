"""Cross-check the new worker against the original copy-clock implementation."""

import argparse
import json
import lzma
import subprocess
from pathlib import Path


def verify(binary, dev):
    with lzma.open(dev) as src:
        for task, line in zip(("cliff", "lake", "inventory"), src, strict=True):
            for row in json.loads(line):
                spec = row["spec"]
                if spec["task"] != task:
                    raise ValueError("task")
                raw = subprocess.check_output(
                    [binary, "--decisions", str(row["model_seed"]), json.dumps(spec)]
                )
                baseline = json.loads(raw)
                if baseline["legal"] != row["legal"] or baseline["spec"] != spec:
                    raise ValueError("inconsistent spec")
                for clock in ("stable", "14", "28"):
                    old = baseline["arms"]["huber"][clock]
                    new = row["arms"][clock]
                    for key in ("unstable", "copies"):
                        if new[key] != old[key]:
                            raise ValueError((task, clock, key))
                    step, late, flat = new["scores"][-1]
                    if (
                        step != 1344
                        or flat != [x for group in old["values"] for x in group]
                        or late != old["tail"][0]
                    ):
                        raise ValueError((task, clock, "final readout"))
            print(task, "6 matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    verify(args.binary.resolve(strict=True), args.archive)
