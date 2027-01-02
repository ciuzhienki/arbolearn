# usage: python3 -BS runner.py --cpu N [--seeds FILE] [--records DIR] [--check]
"""Run all four panels on one CPU without a Rust toolchain on the timing host."""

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
    names,
    read,
    require,
    seeds,
)

if not Path(__file__).with_name("collect.py").exists():
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from collect import load

USAGE = "python3 -BS runner.py --cpu N [--seeds FILE] [--records DIR] [--check]"
HERE = Path(__file__).resolve().parent
TEST = "dqn::plan::cpu::decision::compute::window::panel"
PREFIX = "crates/bench/compare/compute/system/"


def governor(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
    return path.read_text().strip() if path.is_file() else "unknown"


def pin(cpu):
    require(cpu in os.sched_getaffinity(0), "CPU unavailable")
    os.sched_setaffinity(0, {cpu})
    require(os.sched_getaffinity(0) == {cpu}, "affinity mismatch")
    parts = Path("/proc/cpuinfo").read_text().split("\n\n")
    for part in parts:
        info = {
            k.strip(): v.strip()
            for line in part.splitlines()
            for k, _, v in [line.partition(":")]
        }
        if info.get("processor") == str(cpu):
            break
    else:
        raise ValueError("processor unavailable")
    if platform.machine() == "aarch64":
        model = f"implementer {info['CPU implementer']} part {info['CPU part']}"
    else:
        model = " ".join(info["model name"].replace("@", " ").split())
    return {
        "cpu": model,
        "libc": os.confstr("CS_GNU_LIBC_VERSION"),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "affinity": [cpu],
        "governor": governor(cpu),
        "clock_ns": max(1, round(1e9 * time.get_clock_info("monotonic").resolution)),
        "threads": 1,
        "bits": 8 * struct.calcsize("P"),
    }


def identities():
    cfg = json.loads((HERE / "build.json").read_bytes())
    require(
        cfg["binary"] == digest(HERE / "system-runner")
        and cfg["study"] == digest(HERE / "study.sha256"),
        "changed runner",
    )
    study = {
        path: sha
        for sha, path in (
            line.split("  ", 1)
            for line in (HERE / "study.sha256").read_text().splitlines()
        )
    }
    for field, path in (
        ("runner", "window/runner.py"),
        ("validator", "window/panel.py"),
        ("model", "window/model.py"),
        ("sampler", "replay.py"),
        ("collector", "collect.py"),
        ("source", "window/base.sha256"),
        ("seeds", "window/seeds.sha256"),
    ):
        local = HERE / Path(path).name
        require(digest(local) == study[PREFIX + path], "changed collector")
        value = (
            local.read_text().split()[0]
            if field in ("source", "seeds")
            else digest(local)
        )
        require(cfg[field] == value, "inconsistent build identity")
    return cfg


def write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    require(path.read_bytes() == data, "incomplete write")


def launch(path, env, host, seed, number, spans):
    path.mkdir()
    request = {"seed": seed, "trial": number, "selected": spans, "warmup": WARMUP}
    write_new(path / "panel.json", encoded(request))
    cpu = host["affinity"][0]
    before = load()
    initial = governor(cpu)
    write_new(path / "before.json", encoded({"cpu": before, "governor": initial}))
    check_load(before, host, [initial])
    cmd = [HERE / "system-runner", "--ignored", "--exact", TEST, "--test-threads=1"]
    begin = time.perf_counter_ns()
    with (
        (path / "process.log").open("xb") as log,
        subprocess.Popen(
            cmd, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as child,
    ):
        status = child.wait()
    elapsed = time.perf_counter_ns() - begin
    after = load()
    final = governor(cpu)
    write_new(
        path / "after.json",
        encoded({"cpu": after, "governor": final, "status": status}),
    )
    require(status == 0, "incomplete fit")
    check_load(after, host, [final])
    rows = [
        json.loads(line) for line in (path / "rows.jsonl").read_bytes().splitlines()
    ]
    pid = check_rows(rows, seed, number, spans)
    require(pid == child.pid, "process mismatch")
    return rows, {
        "pid": pid,
        "start_ns": begin,
        "elapsed_ns": elapsed,
        "before": before,
        "after": after,
        "governors": [initial, final],
    }


def run(folder, env, host, cfg, values, key):
    arch = host["arch"]
    earlier = list(PANELS)[: list(PANELS).index(key)]
    require(
        {p.name for p in folder.iterdir()} == names(arch, earlier),
        "incomplete earlier registration",
    )
    _, panels, used, previous, spans, _ = read(folder, earlier, host, cfg, values)
    registration = attempt(key, host, cfg, previous, spans)
    write_new(folder / f"{arch}-{key}.attempt.json", encoded(registration))
    work = Path(tempfile.mkdtemp(prefix="work-", dir=folder.parent))
    lo, hi = PANELS[key]
    before = load()
    write_new(work / "before.json", encoded(before))
    check_load(before, host)
    begin = time.perf_counter_ns()
    rows = []
    launches = []
    for number, seed in enumerate(values[lo:hi]):
        current, info = launch(work / str(number), env, host, seed, number, spans)
        identity = (info["pid"], info["start_ns"])
        require(identity not in used, "repeated process")
        used.add(identity)
        rows.extend(current)
        launches.append(info)
    elapsed = time.perf_counter_ns() - begin
    header = dict(
        **registration,
        elapsed_ns=elapsed,
        launches=launches,
        before=before,
        after=load(),
    )
    write_new(work / "header.json", encoded(header))
    check_panel(header, rows, values[lo:hi], spans)
    archive = lzma.compress(b"".join(map(encoded, [header, *rows])))
    write_new(folder / f"{arch}-{key}.jsonl.xz", archive)
    if key == "validation":
        write_new(
            folder / f"{arch}-selection.json", encoded(choose({**panels, key: rows}))
        )
    shutil.rmtree(work)
    print(f"{key} complete", flush=True)


def collect(args):
    cfg = identities()
    host = pin(args.cpu)
    check_metadata(host, cfg)
    values = seeds(args.seeds, cfg["seeds"])
    env = {
        "PATH": os.defpath,
        "LANG": "C",
        "RAYON_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if args.check:
        observation = load()
        print(host, observation, flush=True)
        check_load(observation, host)
        result = subprocess.check_output(
            [HERE / "system-runner", "compute::window::", "--test-threads=1"], env=env
        )
        require(b"4 passed; 0 failed; 1 ignored" in result, "incomplete offline checks")
        print("runner checks passed")
        return
    args.records.mkdir(parents=True, exist_ok=True)
    require(
        not args.records.is_symlink() and not any(args.records.iterdir()),
        "choose an empty directory",
    )
    # Bind one attempt to this deployed build even if the records directory changes.
    marker = HERE / f"started-{cfg['study']}.json"
    write_new(marker, encoded(attempt("develop", host, cfg, None, None)))
    for key in PANELS:
        require(identities() == cfg, "changed executable or inputs")
        run(args.records, env, host, cfg, values, key)
    require(
        marker.read_bytes()
        == (args.records / f"{host['arch']}-develop.attempt.json").read_bytes(),
        "changed start marker",
    )
    read(args.records, PANELS, host, cfg, values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seeds", type=Path, default=HERE / "seeds.txt")
    cli.add_argument("--records", type=Path, default=Path("records"))
    cli.add_argument("--check", action="store_true")
    collect(cli.parse_args())
