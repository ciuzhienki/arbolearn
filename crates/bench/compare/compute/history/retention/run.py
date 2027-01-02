"""Collect the fixed panels locally or prepare and check one staged panel at a time."""

import argparse
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import execute
import program as p
from data import decode


def load_controls(folder):
    controls = {}
    lines = (folder / "selected.tsv").read_text().splitlines()
    for line in lines[1:]:
        task, v, t, mode, name, memory, readout, _ = line.split("\t")
        controls[task, int(v), int(t), mode, name] = (
            p.m.ARMS.index(memory),
            p.m.READOUTS.index(readout),
        )
    p.require(len(controls) == 56, "wrong selection count")
    return controls


def stage(folder, work, panel, accept=False):
    path = folder / "workflow.json"
    lock = folder / "selected.tsv"
    start = time.perf_counter()
    if panel == "development" and not accept:
        folder.mkdir(parents=True, exist_ok=True)
        p.require(not any(folder.iterdir()), "destination must be empty")
        info = {
            "source": p.source(),
            "compiler": subprocess.check_output(
                ["rustc", "--version"], text=True
            ).strip(),
            "flags": p.FLAGS,
            "python": platform.python_version(),
            "binary": p.digest(work / "worker"),
            "panels": {},
        }
    else:
        info = json.loads(path.read_text())
    completed = info["panels"]
    p.require(
        tuple(completed) == tuple(p.PANELS)[: list(p.PANELS).index(panel)],
        "panel order",
    )
    p.require(
        info["source"] == p.source() and info["binary"] == p.digest(work / "worker"),
        "input drift",
    )
    controls = {}
    if panel != "development":
        p.require(p.digest(lock) == info["selection"], "changed choices")
        controls = load_controls(folder)
    root = p.roots()[panel]
    req = work / (panel + ".req")
    if not accept:
        with req.open("xb") as f:
            for *_, packet in p.jobs(panel, root, controls):
                f.write(packet)
        info["pending"] = {
            "name": panel,
            "digest": p.digest(req),
            "prepare_s": time.perf_counter() - start,
        }
    else:
        current = info.pop("pending")
        meta = json.loads((folder / (panel + ".json")).read_text())
        p.require(
            current["name"] == panel
            and p.digest(req) == current["digest"] == meta["request"]
            and info["binary"] == meta["binary"],
            "staged job mismatch",
        )
        values, _, _, actions = decode(folder, panel, root, controls)
        if panel == "development":
            _, rows = p.tune(values)
            with lock.open("x") as f:
                f.write(rows)
            info["selection"] = p.digest(lock)
        current["actions"] = actions
        current["check_s"] = time.perf_counter() - start
        completed[panel] = current
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as output:
        output.write(json.dumps(info, indent=2) + "\n")
    Path(output.name).replace(path)
    print(panel, "checked" if accept else "prepared", flush=True)


def collect(folder, workers):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        exe = work / "worker"
        p.compile_worker(exe)
        for panel in p.PANELS:
            stage(folder, work, panel)
            execute.execute(
                exe, work / (panel + ".req"), folder / (panel + ".gz"), workers
            )
            stage(folder, work, panel, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--work", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", choices=p.PANELS)
    group.add_argument("--accept", choices=p.PANELS)
    args = parser.parse_args()
    panel = args.prepare or args.accept
    if panel:
        p.require(args.work is not None, "need staging directory")
        stage(args.records, args.work, panel, bool(args.accept))
    else:
        collect(args.records, args.workers)
