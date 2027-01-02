"""Run one registered section. Never resume in a partially written directory."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic_ns

from slate import (
    HERE,
    PANELS,
    ROUNDS,
    checks,
    cold,
    digest,
    panel,
    require,
    secrets,
    trace,
    verify,
)

sys.path.insert(1, str(HERE.parent / "propagation"))
from collect import monitor

SECTIONS = ("check", *PANELS, "first", "trace")


def schedule(keys, name):
    if name == "check":
        yield list(checks(keys["validation"]))
    elif name == "first":
        for job in cold(keys["validation"]):
            yield [job]
    elif name == "trace":
        yield list(trace(keys["validation"]))
    else:
        yield list(panel(keys[name], 3 if name == "validation" else ROUNDS))


def compilations(log):
    # Keep the kernel IDs, physical shapes, and a hash of each complete log
    # entry. Avoid retaining another copy of the generated CUDA sources.
    records = log.split(b"[START_KERNEL_COMPILATION]\n")
    require(
        len(records) == 1 + log.count(b"[END_KERNEL_COMPILATION]"), "incomplete JIT log"
    )
    for item in records[1:]:
        body, sep, _ = item.partition(b"[END_KERNEL_COMPILATION]")
        match = re.search(
            rb"type: ([^\n]+),\n    address_type: (\w+),\n    cube_dim: Dim3 \{\n"
            rb"        x: (\d+),\n        y: (\d+),\n        z: (\d+),",
            body,
        )
        require(match and sep, "missing kernel identity")
        yield "\t".join([*(g.decode() for g in match.groups()), digest(body)]) + "\n"


def invoke(program, records, name, groups):
    elapsed = []
    with (records / "observations.tsv").open("xb") as output:
        for i, jobs in enumerate(groups):
            text = "".join(j.line() for j in jobs)
            env = os.environ.copy()
            with tempfile.TemporaryDirectory() as empty:
                if name == "first":
                    env.update(CUDA_CACHE_PATH=empty, XDG_CACHE_HOME=empty)
                if name == "trace":
                    env["CUBECL_DEBUG_LOG"] = "stderr"
                start = monotonic_ns()
                result = subprocess.run(
                    [str(program)],
                    input=text.encode(),
                    capture_output=True,
                    check=False,
                    env=env,
                )
                elapsed.append(monotonic_ns() - start)
            if result.returncode != 0:
                sys.stderr.buffer.write(result.stderr[-1600:])
                result.check_returncode()
            if name == "trace":
                (records / "kernels.tsv").write_text(
                    "".join(compilations(result.stderr))
                )
            else:
                require(
                    not result.stderr,
                    f"unexpected driver message {result.stderr[:160]!r}",
                )
            output.write(result.stdout.partition(b"\n")[2] if i else result.stdout)
            output.flush()
    return elapsed


def describe(program, section):
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "-i",
            "0",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return {
        "device": gpu,
        "cpu": cpu,
        "arch": platform.machine(),
        "platform": platform.system(),
        "driver": digest(program.read_bytes()),
        "cpus": sorted(os.sched_getaffinity(0)),
        "section": section,
        "compiler": subprocess.check_output(["rustc", "-V"], text=True).strip(),
    }


def run(program, directory, name, keys):
    verify()
    meta = describe(program, name)
    groups = list(schedule(keys, name))
    jobs = "".join(j.line() for group in groups for j in group)
    meta["jobs"] = digest(jobs.encode())
    directory.mkdir(parents=True)
    with monitor(directory / "gpu.csv", meta["cpus"]):
        meta["elapsed_ns"] = invoke(program, directory, name, groups)
    (directory / "machine.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2) + "\n"
    )
    print(name, len(jobs.splitlines()), meta["elapsed_ns"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("sections", nargs="+", choices=SECTIONS)
    parser.add_argument("--keys", type=Path, default=HERE / "reveal.txt")
    args = parser.parse_args()
    for item in args.sections:
        run(
            args.program.resolve(),
            args.records / item,
            item,
            secrets(args.keys, early=item not in ("a", "b")),
        )
