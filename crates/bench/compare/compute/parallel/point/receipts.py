"""Verify the saved separate processes and recompute their timings without regenerating seeds."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from math import prod
from pathlib import Path
from statistics import median

from deploy import ARMS, GROUPS, batch
from jobs import SHAPES, TASKS, require

RECEIPT = "ec4f33a9524ca9275ea4a7e17e6e15641afb3cdbca58199fbd3d0e181dc6a060"
PANELS = ("x86", "cuda", "hw1/records", "isolated/x86", "smt/busy/x86", "smt/idle/x86")


def inputs(path, group):
    # The raw observations include every shape, task, and repetition. No random inputs are reconstructed or passed to a collector on this path.
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    width = 4 * len(TASKS)
    schedule = []
    expected = {
        f"a-{i:02d}-{name}" for i in range(4 * group, 4 * group + 4) for name in SHAPES
    }
    for index in range(0, len(rows), width):
        tag = rows[index]["case"]
        shape = tag.split("-")[-1]
        require(tag in expected, "unexpected world or duplicate")
        expected.remove(tag)
        order = ",".join(row["arm"] for row in rows[index : index + 4])
        require(order in ("0,1,1,0", "1,0,0,1"), "within-process order")
        schedule.append(f"{tag} warm unavailable {SHAPES[shape]} {order}")
    require(not expected, "missing worlds")
    return schedule


def check(folder, gpu):
    launches = iter((folder / "times.jsonl").read_text().splitlines())
    builds = {}
    measured = defaultdict(list)
    for group in range(GROUPS):
        schedule = inputs(folder / f"{group:02}-base.tsv", group)
        samples = {}
        result = None
        for arm in (ARMS if group % 2 == 0 else ARMS[::-1]):
            i, name, digest, ns, _ = json.loads(next(launches))
            require(i == group and name == arm and ns > 0, "launch order")
            require(builds.setdefault(arm, digest) == digest, "changed program")
            words, samples[arm] = batch(folder, f"{i:02}-{arm}", schedule, gpu)
            require(result is None or words == result, "different outputs")
            result = words
        old, new = (samples[name] for name in ARMS)
        pooled = defaultdict(list)
        for tag in old:
            for task in TASKS:
                value = new[tag][task] / old[tag][task]
                pooled["all"].append(value)
                if task != "soft":
                    pooled["point"].append(value)
                if task == "value" and tag.endswith("-wide"):
                    pooled["wide"].append(value)
        for key, ratios in pooled.items():
            measured[key].append(prod(ratios) ** (1 / len(ratios)))
    require(next(launches, None) is None and len(set(builds.values())) == 2, "launches")
    return measured


def verify(root):
    receipt = (root / "public-records.sha256").read_bytes()
    require(hashlib.sha256(receipt).hexdigest() == RECEIPT, "unknown receipt")
    for line in receipt.decode().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        require(
            not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"changed record {name}",
        )
    for part in ("plain/hw1b/records", "plain/x86", "plain/cuda"):
        yield part, check(root / part, part.endswith("/cuda"))
    for part in PANELS:
        for panel in ("a", "b"):
            folder = f"counts/{part}/{panel}"
            yield folder, check(root / folder, part == "cuda")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for panel, outcomes in verify(cli.parse_args().root):
        for outcome, values in outcomes.items():
            print(
                panel, outcome,
                *(f"{n:.6f}" for n in (
                    median(values), min(values), max(values),
                    median(values[::2]), median(values[1::2])
                ))
            )
