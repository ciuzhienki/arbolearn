"""Controlled CPU interference experiment. Keep these results separate from timing gates."""

import argparse
import csv
import hashlib
import json
import os
import random
import select
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import monotonic_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_table
from _timing import p95
from audits.cpu import details
from control_config import call, process, read
from control_profiling import pinned_core, report_core


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def start(program, spec, cpu):
    with process(
        ["taskset", "-c", str(cpu), program, json.dumps(spec), "--serve"]
    ) as worker:
        header = read(worker)
        require(header["backend"] == "cpu", "expected CPU worker")
        sample = pinned_core(worker)
        require(sample and sample.cpu == cpu, "lost CPU affinity")
        initial = call(worker, {"train": 24})["times_ns"]
        yield worker, initial


def compare(worker, other):
    """Block the second worker on IPC only after its longer train request."""
    if other is not None:
        other.stdin.write('{"train":200}\n')
        other.stdin.flush()
    core = pinned_core(worker)
    begin = monotonic_ns()
    record = call(worker, {"train": 41})
    elapsed = monotonic_ns() - begin
    summary = details(report_core(core, pinned_core(worker)))
    if other is not None:
        require(
            not select.select([other.stdout], [], [], 0)[0],
            "interfering worker finished too early",
        )
        aux = read(other)
        require(
            record["values"] == aux["values"] and record["losses"] == aux["losses"],
            "worker outputs disagree",
        )
    times = record["times_ns"]
    require(len(times) == 41 and 0 < sum(times) <= elapsed, "invalid timing window")
    return summary | {
        "median_ns": median(times),
        "p95_ns": p95(times),
        "block_ns": elapsed,
        "train_ns": sum(times),
    }


def run(args, trials):
    core, sibling, other = args.cpus
    require(len(set(args.cpus)) == 3, "need three distinct logical CPUs")
    order = random.Random(args.order_seed)
    tags = ["idle", "other", "sibling"]
    for name in args.cases:
        trial = trials[name]
        spec = trial["spec"]
        require(trial["backend"] == "cpu", "expected CPU replay")
        for rep in range(args.repeats):
            order.shuffle(tags)
            with (
                start(args.program, spec, core) as (main, warm),
                start(args.program, spec, sibling) as (shared, _),
                start(args.program, spec, other) as (separate, _),
            ):
                peers = pinned_core(main).siblings
                require(
                    peers and sibling in peers and other not in peers,
                    "wrong CPU topology",
                )
                for tag in tags:
                    rival = {"idle": None, "sibling": shared, "other": separate}[tag]
                    yield {
                        "case": name,
                        "replay": trial["replay_sha256"],
                        "rep": rep,
                        "condition": tag,
                        "sibling": sibling,
                        "other": other,
                        "first_ns": warm[0],
                        "warm_ns": median(warm[1:]),
                    } | compare(main, rival)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("csv", type=Path)
    cli.add_argument("cases", nargs="+")
    cli.add_argument(
        "--cpus",
        nargs=3,
        metavar=("PRIMARY", "SIBLING", "OTHER"),
        type=int,
        required=True,
    )
    cli.add_argument("--repeats", type=int, default=12)
    cli.add_argument("--order-seed", type=int, default=238654)
    args = cli.parse_args()
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    report = json.loads(args.report.read_bytes())
    control_table.check_report(report)
    control_table.check_measurements(report)
    digest = hashlib.sha256(args.program.read_bytes()).hexdigest()
    require(
        report["workers"] == 1 and report["program_sha256"] == digest,
        "different program or worker count",
    )
    require(
        set(args.cases) <= report["results"].keys() and args.repeats > 0,
        "unknown case or no repeats",
    )
    writer = None
    with args.csv.open("x", newline="") as output:
        for row in run(args, report["results"]):
            if writer is None:
                writer = csv.DictWriter(
                    output, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
            output.flush()


if __name__ == "__main__":
    main()
