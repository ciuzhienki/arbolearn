"""Contrast two kernels on the same development trees and validate every timing."""

import argparse
import csv
import hashlib
import itertools
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

# The only source difference between these drivers is the point shortcut.
ORDER = ("wave", "point", "point", "wave")
TASKS = ("labels", "value", "rank")
CASES = (("mixed", 8, 64), ("chain", 2, 96), ("sparse", 128, 16), ("chance", 8, 128))
ROWS = (1, 60, 61, 240)
HEADER = ["case", "task", "arm", "ns", "words", "hash", "retained"]


def requests():
    yield "warmup warm 7 17 4 20 f32 mixed 0,1,1,0"
    jobs = []
    for (task, actions, visits), rows, repeat in itertools.product(
        CASES, ROWS, range(3)
    ):
        key = f"{task}-{rows}-{repeat}"
        seed = int.from_bytes(
            hashlib.sha256(("isolate/" + key).encode()).digest()[:8], "big"
        )
        order = "1,0,0,1" if seed % 2 else "0,1,1,0"
        jobs.append(f"{key} warm {seed} {rows} {actions} {visits} f32 {task} {order}")
    random.Random(1307).shuffle(jobs)
    yield from jobs


def run(directory, wave, point):
    directory.mkdir(parents=True)
    payload = "\n".join(requests()) + "\n"
    (directory / "requests").write_text(payload)
    for i, name in enumerate(ORDER):
        with (directory / f"{i}-{name}.tsv").open("x") as output:
            subprocess.run(
                [wave if name == "wave" else point],
                input=payload,
                stdout=output,
                text=True,
                check=True,
            )


def verify(directory):
    signatures = {}
    ratios = defaultdict(list)
    words = 0
    for i, name in enumerate(ORDER):
        with (directory / f"{i}-{name}.tsv").open() as stream:
            reader = csv.reader(stream, delimiter="\t")
            if next(reader, None) != HEADER:
                raise ValueError("unexpected timing header")
            for request in requests():
                case, *_, order = request.split()
                for task in TASKS:
                    times = [[], []]
                    for arm in order.split(","):
                        row = next(reader, None)
                        if (
                            not row
                            or len(row) != len(HEADER)
                            or row[:3] != [case, task, arm]
                            or int(row[3]) <= 0
                        ):
                            raise ValueError(
                                f"missing or invalid timing for {case} {task} {arm}"
                            )
                        if signatures.setdefault((case, task), row[4:]) != row[4:]:
                            raise ValueError(
                                f"output or storage changed for {case} {task}"
                            )
                        if int(row[4]) <= 0 or len(row[5]) != 16 or int(row[6]) <= 0:
                            raise ValueError("invalid receipt")
                        words += int(arm) * int(row[4])
                        times[int(arm)].append(int(row[3]))
                    if case != "warmup":
                        ratios[case, task, name].append(sum(times[1]) / sum(times[0]))
            if next(reader, None) is not None:
                raise ValueError("trailing rows")
    return ratios, words


def report(directory):
    ratios, words = verify(directory)
    print("words", words)
    print("pattern rows task wave/base combined/base paired_ratio")
    for (pattern, _, _), n, task in itertools.product(CASES, ROWS, TASKS):
        values = []
        for j in range(3):
            key = f"{pattern}-{n}-{j}"
            a, b = (median(ratios[key, task, name]) for name in ("wave", "point"))
            values.append((a, b, b / a))
        print(
            pattern,
            n,
            task,
            *(f"{median(col):.4f}" for col in zip(*values, strict=True)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--run", nargs=2, type=Path, metavar=("WAVE", "POINT"))
    args = parser.parse_args()
    if args.run:
        run(args.directory, *args.run)
    report(args.directory)
