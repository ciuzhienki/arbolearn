"""Run a single controlled development study. Keep root and successor barriers separate."""

import argparse
import gzip
import os
import platform
import resource
import shutil
import subprocess
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock
from time import time_ns

from calibrate import PANEL, setup
from engine import Engine
from plans import GAMES, ROOT, TURNS, Job, at, schedule
from positions import MODEL, checksum, continuation, encode, expect

HERE = Path(__file__).resolve().parent
WARM = list(PANEL)


def inventory():
    source = ROOT / "source.sha256"
    names = set()
    for line in source.read_text().splitlines():
        digest, name = line.split("  ")
        expect(
            name not in names and checksum(ROOT / name) == digest,
            "source mismatch " + name,
        )
        names.add(name)
    required = {p.name for p in ROOT.glob("*.py")}
    required.update(
        {
            "../drawset/baselines.py",
            "../drawset/draw.py",
            "../drawset/snis.py",
            "protocol.md",
        }
    )
    expect(required <= names, "incomplete source inventory")
    return checksum(source)


def bound(key):
    expect(len(key) == 32, "key length")
    digest = sha256(key).hexdigest()
    source = inventory()
    expected = f"{digest}  key.bin\n{source}  source.sha256\n"
    expect((HERE / "development.sha256").read_text() == expected, "commitment")
    return digest, source


@contextmanager
def observe(output):
    columns = "timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,driver_version"
    args = [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=" + columns,
        "--format=csv,noheader,nounits",
        "--loop-ms=200",
    ]
    with (
        (output / "device.csv").open("xb") as stream,
        subprocess.Popen(args, stdout=stream) as proc,
    ):
        status = {}
        try:
            for _ in range(100):
                expect(proc.poll() is None, "sensor exited before startup")
                if (output / "device.csv").read_bytes().endswith(b"\n"):
                    break
                try:
                    proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    pass
            else:
                raise TimeoutError("sensor start")
            yield status
        finally:
            status["sensor_early_exit"] = proc.poll() is not None
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def generate(engine, key, sink):
    states = {}
    moves = [() for _ in range(GAMES)]
    for turn in range(TURNS[-1] + 2):
        alive = [g for g in range(GAMES) if turn <= at(len(TURNS) - 1, g)]
        answers = engine.ask([moves[g] for g in alive], policy=True)
        for g, (white, p) in zip(alive, answers, strict=True):
            last = turn == at(len(TURNS) - 1, g)
            if turn - g % 2 in TURNS:
                states[g, turn] = moves[g]
            choice = None if last else continuation(key, g, turn, p)
            sink.write(encode([g, turn, white, p, choice]))
            if not last:
                moves[g] += (choice,)
    return states


def measure(engine, key, states, phase, games, arm):
    start = clock()
    positions = [states[g, at(phase, g)] for g in games]
    roots = engine.ask(positions, policy=True)
    root_end = clock()
    jobs = [
        Job(key, arm, g, history, p)
        for g, history, (_, p) in zip(games, positions, roots, strict=True)
    ]
    menus = [history for job in jobs for history in job.histories()]
    prepared = clock()
    children = engine.ask(menus, policy=False)
    inferred = clock()
    reports = []
    offset = 0
    for job in jobs:
        end = offset + len(job.needs)
        reports.append(job.finish(children[offset:end]))
        offset = end
    expect(offset == len(children), "response count")
    stop = clock()
    return {
        "phase": phase,
        "arm": arm,
        "roots": roots,
        "jobs": reports,
        "times": [start, root_end, prepared, inferred, stop],
    }


def usage(who):
    data = resource.getrusage(who)
    return [data.ru_utime, data.ru_stime, data.ru_maxrss]


def run(engine, key, out, profile):
    controls = engine.ask(WARM, policy=True, timeout=480)
    again = engine.ask(WARM * 32, policy=True)
    expect(again == controls * 32, "preflight drift")
    expect([w for w, _ in controls] == profile["scores"], "calibration drift")
    start = clock()
    with gzip.open(out / "games.jsonl.gz", "xb", compresslevel=3) as sink:
        states = generate(engine, key, sink)
    split = clock()
    with gzip.open(out / "calls.jsonl.gz", "xb", compresslevel=3) as sink:
        for phase, games, arm in schedule():
            record = measure(engine, key, states, phase, games, arm)
            sink.write(encode(record))
    return {
        "control": controls,
        "generation_ns": split - start,
        "service_ns": clock() - split,
    }


def collect(binary, model, out, key, work):
    commitment, source = bound(key)
    out.mkdir()
    binary = Path(binary).resolve(strict=True)
    signature = checksum(binary)
    profile = setup(work, binary)
    info = {
        "binding": [commitment, source],
        "binary": signature,
        "model": MODEL,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cores": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
    }
    expect(len(info["cores"]) == 3 and info["nice"] == 15, "CPU settings")
    threads, batch = profile["chosen"]
    start = clock()
    utc_start = time_ns()
    engine = Engine(binary, model, work, threads=threads, batch=batch)
    try:
        with observe(out) as status:
            before = usage(resource.RUSAGE_CHILDREN)
            with engine:
                expect(profile["gpu"] == engine.gpu, "device changed")
                report = run(engine, key, out, profile)
            after = usage(resource.RUSAGE_CHILDREN)
    except BaseException as error:
        (out / "failed.json").write_bytes(
            encode(
                {
                    "info": info,
                    "kind": type(error).__name__,
                    "time_ns": time_ns(),
                    "waves": engine.ledger,
                }
            )
        )
        raise
    stop = clock()
    utc_end = time_ns()
    report.update(
        info=info,
        utc=[utc_start, utc_end],
        profile=profile,
        **status,
        engine_cpu=[after[i] - before[i] for i in range(2)],
        start=start,
        end=stop,
        waves=engine.ledger,
        network=engine.stats,
        parent=usage(resource.RUSAGE_SELF),
        children=usage(resource.RUSAGE_CHILDREN),
        launch_ns=engine.launch_ns,
    )
    expect(checksum(binary) == signature and checksum(model) == MODEL, "engine changed")
    expect(bound(key) == (commitment, source), "inputs changed")
    with (out / "session.json").open("xb") as file:
        file.write(encode(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("key", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--binary", default=shutil.which("katago"))
    args = parser.parse_args()
    expect(args.binary, "KataGo is missing")
    collect(
        args.binary, args.model, args.work / "records", args.key.read_bytes(), args.work
    )
