"""Choose a correction for the Arm visits regression on reused development worlds."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from deploy import batch
from jobs import TASKS, requests, require

def order(phase, arms):
    # Balance monotone drift without claiming independent timing samples.
    first = arms if phase == "dev" else ("raw", arms[-1], "base", "scan", "direct")
    return first + first[::-1]


def measure(builds, out, inputs, cpu, arms):
    os.sched_setaffinity(0, {cpu})
    out.mkdir()
    programs = {name: builds / name for name in arms}
    digests = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in programs.items()
    }
    require(len(set(digests.values())) == len(arms), "identical arms")
    (out / "programs.json").write_text(json.dumps(digests, indent=2))
    for phase, lines in inputs.items():
        payload = ("\n".join(lines) + "\n").encode()
        for index, arm in enumerate(order(phase, arms)):
            tag = f"{phase}-{index}-{arm}"
            with (
                (out / f"{tag}.tsv").open("xb") as log,
                (out / f"{tag}.err").open("xb") as errors,
            ):
                start = time.perf_counter_ns()
                subprocess.run(
                    [programs[arm]],
                    input=payload,
                    stdout=log,
                    stderr=errors,
                    check=True,
                )
                ns = time.perf_counter_ns() - start
                print(tag, ns, os.getloadavg(), flush=True)


def report(out, phase, lines, arms):
    control = None
    clocks = defaultdict(lambda: defaultdict(list))
    for index, arm in enumerate(order(phase, arms)):
        words, samples = batch(out, f"{phase}-{index}-{arm}", lines, False)
        if control is None:
            control = words
        require(words == control, "changed output or retained bytes")
        for label, row in samples.items():
            for task in TASKS:
                clocks[arm][label, task].append(row[task])
    eligible = []
    for arm in arms[1:]:
        cells = defaultdict(list)
        for (label, task), times in clocks[arm].items():
            ratio = sum(times) / sum(clocks["base"][label, task])
            shape = label.split("-")[-1]
            cells[task].append(ratio)
            cells[shape, task].append(ratio)
            cells["all"].append(ratio)
        value = geometric_mean(cells["value"])
        wide = median(cells["wide", "value"])
        overall = geometric_mean(cells["all"])
        worst = max((median(v), k) for k, v in cells.items() if isinstance(k, tuple))
        print(phase, arm, value, wide, overall, worst)
        if arm != "direct" and value < 0.98 and wide < 1.05 and overall < 0.95:
            eligible.append((overall, arm))
    print("eligible", phase, sorted(eligible))
    return eligible


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("keys", type=Path)
    cli.add_argument("--builds", type=Path)
    cli.add_argument("--cpu", type=int)
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--lean", action="store_true")
    opts = cli.parse_args()
    arms = ("base", "direct", "scan", "raw", "lean" if opts.lean else "single")
    inputs = {
        p: list(requests((opts.keys / f"{p}.key").read_bytes(), p, fresh=opts.fresh))
        for p in ("dev", "validation")
    }
    if opts.builds:
        if opts.cpu is None:
            cli.error("--builds requires --cpu")
        measure(opts.builds.resolve(), opts.out, inputs, opts.cpu, arms)
    dev, validation = (report(opts.out, p, lines, arms) for p, lines in inputs.items())
    eligible_names = {name for _, name in dev}
    candidates = [item for item in validation if item[1] in eligible_names]
    print("nominee", min(candidates, default=None))
