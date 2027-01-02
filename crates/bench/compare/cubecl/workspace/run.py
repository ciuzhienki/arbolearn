"""Print the CUDA measurement plan. Only --execute launches processes."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import export
import perf
from study import DRIVER, MEMORY, MEMORY_ARMS, ROOT, TRIALS, arguments, certificates


def memory(folder, execute):
    for case, change in MEMORY.items():
        settings = {"engine": "graph", "inference": "graph", "steps": 35} | change
        arms = MEMORY_ARMS[::-1] if case in ("inventory", "single") else MEMORY_ARMS
        dest = folder / ("mem-" + case)
        if execute:
            dest.mkdir()
        for arm in arms:
            cmd = [str(folder / ("q-" + arm)), "--memory", json.dumps(settings)]
            path = dest / (arm + ".json")
            print(shlex.join(cmd), ">", shlex.quote(str(path)), flush=True)
            if execute:
                with path.open("xb") as output:
                    subprocess.run(cmd, cwd=ROOT, stdout=output, check=True, timeout=75)
    if execute:
        export.tables(folder)


def compare(folder, name, execute):
    cmd = [sys.executable, "-B", str(DRIVER), *arguments(name, folder)]
    print(shlex.join(cmd), flush=True)
    if not execute:
        return 0
    if (folder / (name + ".json")).exists():
        raise FileExistsError(name)
    status = subprocess.run(cmd, cwd=ROOT, check=False).returncode
    # Continue after validated regressions. Stop on invalid comparisons.
    if status not in (0, 1):
        raise SystemExit(status)
    rows = perf.tables(folder, [name])["timing.csv"]
    regression = any(r[m + "_regression"] for r in rows for m in ("median", "p95"))
    if status != int(regression):
        raise RuntimeError(f"unexpected comparison exit {status} for {name}")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--trial", choices=list(TRIALS), action="append")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.trial and not args.memory:
        args.memory = True
        args.trial = list(TRIALS)
    names = args.trial or []
    if len(names) != len(set(names)):
        parser.error("duplicate trial")
    folder = args.folder.resolve()
    if args.execute:
        arms = set(MEMORY_ARMS if args.memory else ())
        arms.update(TRIALS[name].arm for name in names)
        if any(not TRIALS[name].jax for name in names):
            arms.add("baseline")
        certificates(folder, arms)
        for arm in arms:
            if not (folder / ("q-" + arm)).is_file():
                raise FileNotFoundError(arm)
        for key in ("CUDA_LAUNCH_BLOCKING", "JAX_DISABLE_JIT"):
            os.environ.pop(key, None)
        os.environ.update(
            RAYON_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MCTS_TEST_CUDA="1",
            CUDARC_CUDA_VERSION="13000",
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            JAX_PLATFORMS="cuda",
            XLA_FLAGS="--xla_gpu_deterministic_ops=true",
            PYTHONDONTWRITEBYTECODE="1",
        )
    if args.memory:
        memory(folder, args.execute)
    status = 0
    for name in names:
        status |= compare(folder, name, args.execute)
    return status


if __name__ == "__main__":
    sys.exit(main())
