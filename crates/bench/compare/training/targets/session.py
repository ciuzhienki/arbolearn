"""Run the registered transfer on a dedicated device with an existing CUDA environment."""
# usage: python3 -B session.py WORK OUTPUT SEEDS --cores A B [--source TREE] [--new]

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from build import BURN, prepare
from collect import collect, grid, require, sha
from review import audit

FEATURES = "profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt"
PINS = {
    "validation": "16528c82ac3719e2beecf284e7b2154ac7f439838f051a728d8d2c63ae2ecc69",
    "a": "07688343015d87404b85a12174b5d5e2ef58179f8af898b804f4a6cb460af109",
    "b": "2975697bfd0986728e9a2b28ab2f69ee4b0b0817fda5b3d6c653bdc66308c5dc",
}


def compile_worker(arm, work, output, source):
    tree = work / arm
    start = time.monotonic()
    print("building", arm, flush=True)
    prepare(tree, arm, source=source)
    shutil.copyfile(tree / "build.sha256", output / (arm + ".sha256"))
    target = work / "target"
    cmd = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "--manifest-path",
        str(BURN / "Cargo.toml"),
        "--example",
        "q_control",
        "--target-dir",
        str(target),
        "--no-default-features",
        "--features",
        FEATURES,
    ]
    with (output / (arm + ".log")).open("xb") as log:
        subprocess.run(cmd, cwd=tree, stdout=log, stderr=subprocess.STDOUT, check=True)
    dest = work / (arm + ".bin")
    shutil.copy2(target / "release/examples/q_control", dest)
    record = {
        "arm": arm,
        "inventory": sha(tree / "build.sha256"),
        "program": sha(dest),
        "elapsed": time.monotonic() - start,
    }
    print(record, flush=True)
    with (output / "build.jsonl").open("a") as f:
        print(json.dumps(record), file=f)
    return dest


def run(options):
    work, output = options.work.resolve(), options.output.resolve()
    work.mkdir()
    output.mkdir()
    os.environ["CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] = "16"

    def get(cmd):
        return subprocess.check_output(cmd, text=True)

    metadata = {
        "compiler": get(["rustc", "-vV"]),
        "device": get(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv",
            ]
        ),
        "features": FEATURES,
        "units": 16,
        "new": options.new,
        "start": time.time_ns(),
    }
    (output / "setup.json").write_text(json.dumps(metadata, indent=2))
    programs = {
        a: compile_worker(a, work, output, options.source)
        for a in ("base", "narrow", "slots")
    }
    os.sched_setaffinity(0, set(options.cores))

    def compare(arm, phase):
        name = arm + "-" + phase
        if phase == "development":
            jobs = list(grid(phase))
        else:
            seed = options.seeds / (phase + ".seed")
            require(options.new or sha(seed) == PINS[phase], "wrong seed")
            jobs = list(grid(phase, seed.read_bytes(), fresh=True))
        dest = output / name
        print("collecting", name, flush=True)
        collect(dest, jobs, {"base": programs["base"], "candidate": programs[arm]})
        with (
            (output / (name + ".log")).open("x") as report,
            contextlib.redirect_stdout(report),
        ):
            status = audit(dest, jobs, phase)
        print(name, status, flush=True)
        return status

    compare("narrow", "development")
    for phase in ("development", "validation", "a", "b"):
        status = compare("slots", phase)
        if (
            not status["exact"]
            or not status["decisions"]
            or (phase == "validation" and not status["timing"])
        ):
            print("stop", phase, flush=True)
            break
    (output / "end.txt").write_text(str(time.time_ns()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("seeds", type=Path)
    cli.add_argument("--cores", nargs=2, type=int, required=True)
    cli.add_argument("--source", type=Path)
    cli.add_argument(
        "--new", action="store_true", help="use new independent 32-byte seed files"
    )
    run(cli.parse_args())
