"""Recheck existing inputs with the sibling reserved or running the same workload."""

import argparse
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import deploy
from jobs import require


@contextmanager
def competing(builds, cpu, lines, directory, panel):
    stop = threading.Event()
    ready = threading.Event()
    payload = ("\n".join(lines) + "\n").encode()

    def work():
        with (directory / f"competitor-{panel}.tsv").open("x") as record:
            while not stop.is_set():
                start = time.perf_counter_ns()
                subprocess.run(
                    ["taskset", "-c", str(cpu), builds / "base"],
                    input=payload,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                print(start, time.perf_counter_ns(), file=record, flush=True)
                ready.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(work)
        try:
            while not ready.wait(0.1):
                if future.done():
                    future.result()
            yield
            require(not future.done(), "lost competitor")
        finally:
            stop.set()
            future.result()


def collect(builds, keys, out, cpu, sibling):
    require(cpu != sibling and {cpu, sibling} <= os.sched_getaffinity(0), "CPU pair")
    layout = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    topo = layout.read_text().strip()
    require(topo == ",".join(map(str, sorted((cpu, sibling)))), "expected SMT pair")
    for condition in ("idle", "busy"):
        (out / condition / "x86").mkdir(parents=True)
    for panel, conditions in (("a", ("idle", "busy")), ("b", ("busy", "idle"))):
        key = (keys / f"{panel}.key").read_bytes()
        _, _, sample = next(deploy.blocks(key, fresh=True))
        for condition in conditions:
            dest = out / condition
            (dest / f"{panel}.key").write_bytes(key)
            folder = dest / "x86" / panel
            print(panel, condition, topo, flush=True)
            if condition == "busy":
                with competing(builds, sibling, sample, dest / "x86", panel):
                    deploy.collect(builds, folder, cpu, key, fresh=True)
            else:
                deploy.collect(builds, folder, cpu, key, fresh=True)
            deploy.report(folder, key, False, fresh=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("keys", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--sibling", type=int, required=True)
    args = cli.parse_args()
    collect(args.builds.resolve(), args.keys, args.out, args.cpu, args.sibling)
