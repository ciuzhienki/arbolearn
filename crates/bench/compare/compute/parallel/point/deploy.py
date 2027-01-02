"""Pair distinct production builds in opposite launch orders. Audit first and warm reads."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from jobs import SHAPES, TASKS, requests, require
from review import read

SEED_SHA256 = "7ca44d51726df0d93e1fd4b7869ec3ec42581b769e98eb53054a05a92c363e0b"
ARMS = ("base", "direct")
GROUPS = 12


def blocks(key, *, fresh=False):
    if not fresh:
        require(hashlib.sha256(key).hexdigest() == SEED_SHA256, "wrong deployment key")
    rows = list(requests(key, "a", fresh=True))
    width = 4 * len(SHAPES)
    for group in range(GROUPS):
        order = ARMS if group % 2 == 0 else ARMS[::-1]
        yield group, order, rows[group * width : (group + 1) * width]


def collect(source, out, cpu, key, *, fresh=False):
    os.sched_setaffinity(0, {cpu})
    out.mkdir()
    digests = {
        arm: hashlib.sha256((source / arm).read_bytes()).hexdigest() for arm in ARMS
    }
    require(digests["base"] != digests["direct"], "expected two builds")
    with (out / "times.jsonl").open("x") as stream:
        for group, order, lines in blocks(key, fresh=fresh):
            for arm in order:
                name = f"{group:02d}-{arm}"
                print(name, os.getloadavg(), flush=True)
                payload = ("\n".join(lines) + "\n").encode()
                with (
                    (out / f"{name}.tsv").open("xb") as log,
                    (out / f"{name}.err").open("xb") as checks,
                ):
                    start = time.perf_counter_ns()
                    subprocess.run(
                        [source / arm],
                        input=payload,
                        stdout=log,
                        stderr=checks,
                        check=True,
                    )
                    elapsed = time.perf_counter_ns() - start
                event = [group, arm, digests[arm], elapsed, os.getloadavg()]
                print(json.dumps(event), file=stream, flush=True)


def batch(directory, name, jobs, cuda):
    outputs, costs = read(directory / f"{name}.tsv", jobs, cuda=cuda)
    firsts = [
        line.split()
        for line in (directory / f"{name}.err").read_text().splitlines()
        if line.startswith("FIRST ")
    ]
    summary = {}
    for i, (line, event) in enumerate(zip(jobs, firsts, strict=True)):
        label = line.split()[0]
        _, tag, build, first, digest = event
        require(tag == label and digest == outputs[label, "labels"][1], "first output")
        require(min(int(build), int(first)) > 0, "invalid timing")
        # Keep the first tree and read of each process separately.
        samples = {task: sum(costs[label, task]) / 4 for task in TASKS}
        samples["start" if i == 0 else "combined"] = int(build) + int(first)
        summary[label] = samples
    return outputs, summary


def report(directory, key, cuda, *, fresh=False):
    times = iter((directory / "times.jsonl").read_text().splitlines())
    pairs = defaultdict(list)
    strata = defaultdict(list)
    sums = defaultdict(int)
    hashes = {}
    for group, order, lines in blocks(key, fresh=fresh):
        costs = {}
        control = None
        for arm in order:
            i, actual, digest, ns, _ = json.loads(next(times))
            require((i, actual) == (group, arm), "wrong order")
            require(
                hashes.setdefault(arm, digest) == digest and ns > 0, "changed build"
            )
            sums[arm] += ns
            words, costs[arm] = batch(directory, f"{i:02d}-{arm}", lines, cuda)
            if control is None:
                control = words
            require(control == words, "different public results")
        rows = defaultdict(list)
        for label, old in costs["base"].items():
            for task, base in old.items():
                ratio = costs["direct"][label][task] / base
                rows[task].append(ratio)
                if task in TASKS:
                    rows["all"].append(ratio)
                    if task != "soft":
                        rows["point"].append(ratio)
                    strata[label.split("-")[-1], task].append(ratio)
        for task, ratios in rows.items():
            pairs[task].append(geometric_mean(ratios))
    require(
        next(times, None) is None and len(set(hashes.values())) == 2, "wrong workers"
    )
    for task, values in pairs.items():
        ranked = sorted(values)
        print(
            task,
            *(
                f"{x:.5f}"
                for x in (
                    median(values),
                    ranked[1],
                    ranked[-2],
                    median(values[::2]),
                    median(values[1::2]),
                )
            ),
        )
    print("seconds", {k: round(v / 1e9, 3) for k, v in sums.items()})
    print("largest cell median", max((median(v), *k) for k, v in strata.items()))
    return pairs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--key", type=Path, required=True)
    cli.add_argument("--builds", type=Path)
    cli.add_argument("--cpu", type=int)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    key = args.key.read_bytes()
    if args.builds is not None:
        if args.cpu is None:
            cli.error("--builds requires --cpu")
        collect(args.builds.resolve(), args.directory, args.cpu, key, fresh=args.fresh)
    report(args.directory, key, args.cuda, fresh=args.fresh)
