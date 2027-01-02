"""Compare both prediction collectors on the original development pair."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from gather import STEPS, TASKS, verify

REPLAY = 3577001
INITIAL = 3687001


def read(binary, worker, tag):
    env = dict(
        os.environ,
        RAYON_NUM_THREADS="1",
        ARBOLEARN_REPLAY=str(REPLAY),
        ARBOLEARN_INITIAL=str(INITIAL),
    )
    raw = subprocess.check_output(
        [binary, "--ignored", "--exact", worker, "--nocapture", "--test-threads=1"],
        env=env,
    )
    return [
        json.loads(line.removeprefix(tag))
        for line in raw.splitlines()
        if line.startswith(tag)
    ]


def compare(binary):
    original = read(binary, "snapshots::collect", b"snapshot,")
    later = read(binary, "tests::average::collect", b"single,")
    for task, old, new in zip(TASKS, original, later, strict=True):
        verify(new, task, REPLAY, INITIAL)
        if (
            old["spec"] != {**new["spec"], "sync": 14}
            or old["model_seed"] != INITIAL
            or old["legal"] != new["legal"]
        ):
            raise ValueError("unmatched comparison")
        selected = {name: series for name, clock, series in old["arms"] if clock == 28}
        for loss, points, _ in new["trials"]:
            predictions = dict(points)
            for t, (step, _, q) in zip(STEPS[128], selected[loss], strict=True):
                if t != step or predictions[t] != q:
                    raise ValueError((task, loss, step))
        print(task, "18 sets of legal scores agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    compare(parser.parse_args().binary.resolve(strict=True))
