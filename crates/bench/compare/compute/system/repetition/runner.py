# usage: python3 -BS runner.py PANEL --cpu N --seeds FILE --records DIR
"""Register and verify one uninterrupted, single-CPU repetition panel."""

import argparse
import hashlib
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

if not Path(__file__).with_name("collect.py").exists():
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from collect import PANELS, digest, load, register
from panel import check_load, check_panel, check_rows, check_seeds, require

USAGE = "python3 -BS runner.py PANEL --cpu N --seeds FILE --records DIR"
TEST = "dqn::plan::cpu::decision::compute::repetition::panel"
HERE = Path(__file__).resolve().parent


def pin(cpu):
    require(cpu in os.sched_getaffinity(0), "CPU unavailable")
    os.sched_setaffinity(0, {cpu})
    require(os.sched_getaffinity(0) == {cpu}, "affinity mismatch")
    model = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        key, _, value = line.partition(":")
        model.setdefault(key.strip(), value.strip())
    name = model.get("model name") or (
        f"implementer {model['CPU implementer']} part {model['CPU part']}"
    )
    governor = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
    return {
        "arch": platform.machine(),
        "cpu": name,
        "affinity": [cpu],
        "governor": governor.read_text().strip() if governor.is_file() else "unknown",
        "clock_ns": max(1, round(1e9 * time.get_clock_info("monotonic").resolution)),
        "bits": struct.calcsize("P") * 8,
        "threads": 1,
    }


def previous(folder, phase, host, config, seeds):
    """Check all earlier registrations and outputs before allowing a new attempt."""
    phases = list(PANELS)[: list(PANELS).index(phase)]
    attempts = folder.parent / f"{folder.name}-attempts"
    attempts.mkdir(exist_ok=True)
    for path, suffix in ((folder, "jsonl.xz"), (attempts, "json")):
        expected = {path / f"aarch64-{p}.{suffix}" for p in phases}
        require(
            set(path.iterdir()) == expected
            and all(f.is_file() and not f.is_symlink() for f in expected),
            "attempt sequence",
        )
    pid = set()
    prior = None
    for p in phases:
        low, high = PANELS[p]
        archive = folder / f"aarch64-{p}.jsonl.xz"
        with lzma.open(archive, "rb") as source:
            header = json.loads(source.readline())
            rows = [json.loads(line) for line in source]
        attempt = json.loads((attempts / f"aarch64-{p}.json").read_bytes())
        require(
            attempt == {"panel": p, "host": host, "build": config}
            and all(header[k] == v for k, v in attempt.items())
            and header["previous"] == prior,
            "history changed",
        )
        ids = check_panel(header, rows, seeds[low:high], seeds[0])
        require(ids.isdisjoint(pid), "repeated process")
        pid.update(ids)
        prior = digest(archive)
    return prior, pid


def launch(command, env, work, seed, warmup, trial):
    work.mkdir()
    request = {"seed": seed, "warmup": warmup, "trial": trial}
    (work / "panel.json").write_text(json.dumps(request))
    before = load()
    check_load(before)
    begin = time.perf_counter_ns()
    with (
        (work / "process.log").open("xb") as log,
        subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as proc,
    ):
        result = proc.wait()
    elapsed = time.perf_counter_ns() - begin
    after = load()
    require(result == 0, f"fit failed, retained {work.name}")
    check_load(after)
    rows = [
        json.loads(line) for line in (work / "rows.jsonl").read_bytes().splitlines()
    ]
    require(check_rows(rows, [seed], warmup, trial) == {proc.pid}, "child PID")
    return rows, {
        "before": before,
        "after": after,
        "elapsed_ns": elapsed,
        "pid": proc.pid,
    }


def collect(args):
    config = json.loads((HERE / "build.json").read_bytes())
    binary = HERE / "system-runner"
    for key, name in (
        ("binary", "system-runner"),
        ("study", "study.sha256"),
        ("collector", "collect.py"),
        ("runner", "runner.py"),
        ("validator", "panel.py"),
        ("sampler", "replay.py"),
    ):
        require(config[key] == digest(HERE / name), f"changed {name}")
    manifest = {
        name: checksum
        for checksum, name in (
            line.split() for line in (HERE / "study.sha256").read_text().splitlines()
        )
    }
    for key, file in (
        ("runner", "repetition/runner.py"),
        ("collector", "collect.py"),
        ("validator", "repetition/panel.py"),
        ("sampler", "replay.py"),
    ):
        require(manifest[file] == config[key], "unexpected collector source")
    commitment = f"{config['seeds']}  seeds.txt\n".encode()
    require(
        hashlib.sha256(commitment).hexdigest() == manifest["repetition/seeds.sha256"]
        and digest(args.seeds) == config["seeds"],
        "changed seed file",
    )
    seeds = list(map(int, args.seeds.read_text().splitlines()))
    check_seeds(seeds, config["seeds"])
    host = pin(args.cpu)
    arch = host["arch"]
    require(
        arch == config["arch"] == "aarch64" and host["bits"] == 64,
        "only the registered 64-bit Arm host",
    )
    low, high = PANELS[args.panel]
    folder = args.records.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{arch}-{args.panel}.jsonl.xz"
    require(not output.exists(), "existing panel")
    prior, used = previous(folder, args.panel, host, config, seeds)
    register(folder, host, config, args.panel)
    work = Path(tempfile.mkdtemp(prefix="work-", dir=folder.parent))
    selected = seeds[low:high]
    command = [binary, "--ignored", "--exact", TEST, "--test-threads=1"]
    env = dict(os.environ)
    for name in (
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        env[name] = "1"
    before = load()
    check_load(before)
    begin = time.perf_counter_ns()
    rows, launches = [], []
    for i, seed in enumerate(selected):
        block, record = launch(command, env, work / str(i), seed, seeds[0], i)
        require(record["pid"] not in used, "repeated process")
        used.add(record["pid"])
        rows.extend(block)
        launches.append(record)
    elapsed = time.perf_counter_ns() - begin
    header = {
        "version": 2,
        "host": host,
        "build": config,
        "panel": args.panel,
        "previous": prior,
        "elapsed_ns": elapsed,
        "before": before,
        "after": load(),
        "launches": launches,
    }
    check_panel(header, rows, selected, seeds[0])
    archive = lzma.compress(
        "".join(
            json.dumps(row, sort_keys=True) + "\n" for row in [header, *rows]
        ).encode()
    )
    with output.open("xb") as saved:
        saved.write(archive)
        saved.flush()
        os.fsync(saved.fileno())
    require(output.read_bytes() == archive, "archive write failure")
    shutil.rmtree(work)
    print(f"{args.panel} complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seeds", type=Path, required=True)
    cli.add_argument("--records", type=Path, required=True)
    collect(cli.parse_args())
