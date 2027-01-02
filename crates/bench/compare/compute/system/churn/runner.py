# usage: python3 -BS runner.py PANEL --cpu N --seeds FILE --records DIR
"""Collect one registered panel on a pinned CPU and retain any failed attempt."""

import argparse
import json
import lzma
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from panel import (
    PANELS,
    WARMUP,
    attempt,
    check_load,
    check_metadata,
    check_panel,
    check_rows,
    choose,
    digest,
    encoded,
    read,
    require,
    seeds,
)

if not Path(__file__).with_name("collect.py").exists():
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from collect import load

USAGE = "python3 -BS runner.py PANEL --cpu N --seeds FILE --records DIR"
TEST = "dqn::plan::cpu::decision::compute::churn::panel"
HERE = Path(__file__).resolve().parent
PREFIX = "crates/bench/compare/compute/system/"


def governor(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
    return path.read_text().strip() if path.is_file() else "unknown"


def pin(cpu):
    require(cpu in os.sched_getaffinity(0), "CPU unavailable")
    os.sched_setaffinity(0, {cpu})
    require(os.sched_getaffinity(0) == {cpu}, "affinity mismatch")
    model = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        k, _, v = line.partition(":")
        model.setdefault(k.strip(), v.strip())
    return {
        "cpu": f"implementer {model['CPU implementer']} part {model['CPU part']}",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "affinity": [cpu],
        "governor": governor(cpu),
        "clock_ns": max(1, round(1e9 * time.get_clock_info("monotonic").resolution)),
        "threads": 1,
        "bits": 8 * struct.calcsize("P"),
    }


def write_new(path, data):
    with path.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    require(path.read_bytes() == data, "incomplete write")


def launch(cmd, env, path, request, host):
    path.mkdir()
    write_new(path / "panel.json", encoded(request))
    before = load()
    check_load(before)
    cpu = host["affinity"][0]
    initial = governor(cpu)
    require(initial == host["governor"], "CPU governor changed before launch")
    begin = time.perf_counter_ns()
    with (
        (path / "process.log").open("xb") as log,
        subprocess.Popen(
            cmd, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as child,
    ):
        result = child.wait()
    elapsed = time.perf_counter_ns() - begin
    after = load()
    final = governor(cpu)
    require(final == initial, "CPU governor changed during launch")
    require(result == 0, f"fit failed, retained {path.name}")
    check_load(after)
    rows = [
        json.loads(line) for line in (path / "rows.jsonl").read_bytes().splitlines()
    ]
    pid = check_rows(
        rows, request["seed"], request["warmup"], request["trial"], request["blind"]
    )
    require(pid == child.pid, "process mismatch")
    return rows, {
        "pid": pid,
        "before": before,
        "after": after,
        "elapsed_ns": elapsed,
        "governors": [initial, final],
    }


def identities():
    cfg = json.loads((HERE / "build.json").read_bytes())
    require(
        cfg["binary"] == digest(HERE / "system-runner")
        and cfg["study"] == digest(HERE / "study.sha256"),
        "code changed",
    )
    study = {
        path: sha
        for sha, path in (
            line.split("  ", 1)
            for line in (HERE / "study.sha256").read_text().splitlines()
        )
    }
    for field, path in (
        ("runner", "churn/runner.py"),
        ("validator", "churn/panel.py"),
        ("model", "churn/model.py"),
        ("sampler", "replay.py"),
        ("collector", "collect.py"),
        ("source", "churn/base.sha256"),
        ("seeds", "churn/seeds.sha256"),
    ):
        local = HERE / Path(path).name
        require(digest(local) == study[PREFIX + path], "collector source changed")
        if field in ("source", "seeds"):
            require(local.read_text().split()[0] == cfg[field], "commitment changed")
        else:
            require(digest(local) == cfg[field], "runner identity")
    return cfg


def collect(args):
    cfg = identities()
    host = pin(args.cpu)
    check_metadata(host, cfg)
    values = seeds(args.seeds, cfg["seeds"])
    folder = args.records.absolute()
    folder.mkdir(parents=True, exist_ok=True)
    key = args.panel
    earlier = list(PANELS)[: list(PANELS).index(key)]
    _, panels, used, previous, selected = read(folder, earlier, host, cfg, values)
    registration = attempt(key, host, cfg, previous, selected)
    write_new(folder / f"{key}.attempt.json", encoded(registration))
    work = Path(tempfile.mkdtemp(prefix="work-", dir=folder.parent))
    cmd = [HERE / "system-runner", "--ignored", "--exact", TEST, "--test-threads=1"]
    env = dict(os.environ)
    for k in (
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        env[k] = "1"
    lo, hi = PANELS[key]
    warmup = WARMUP
    before = load()
    check_load(before)
    begin = time.perf_counter_ns()
    launches = []
    rows = []
    for i, seed in enumerate(values[lo:hi]):
        request = {
            "seed": seed,
            "warmup": warmup,
            "trial": i,
            "blind": key in ("a", "b"),
        }
        block, launch_info = launch(cmd, env, work / str(i), request, host)
        require(launch_info["pid"] not in used, "repeated process")
        used.add(launch_info["pid"])
        rows.extend(block)
        launches.append(launch_info)
    elapsed = time.perf_counter_ns() - begin
    header = dict(
        **registration,
        launches=launches,
        elapsed_ns=elapsed,
        before=before,
        after=load(),
    )
    check_panel(header, rows, values[lo:hi], warmup)
    write_new(
        folder / f"{key}.jsonl.xz",
        lzma.compress(b"".join(map(encoded, [header, *rows]))),
    )
    if key == "validation":
        write_new(folder / "selection.json", encoded(choose({**panels, key: rows})))
    shutil.rmtree(work)
    print(f"{key} complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seeds", type=Path, required=True)
    cli.add_argument("--records", type=Path, required=True)
    collect(cli.parse_args())
