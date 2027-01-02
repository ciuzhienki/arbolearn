"""Run balanced, process-isolated GPU pairs from the staged optimizer experiment."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import live_jax as live

# Task, pair count, trajectories in each JAX process, unroll, XLA mode, Rust record.
PANELS = {
    61: ("lake", 12, 1, 1, None, "GROUP"),
    65: ("lake", 12, 1, 4, "default", "SOLO"),
    70: ("cliff", 4, 2, 1, "default", "SOLO"),
}
# One fresh monitor per process makes ru_maxrss independent of earlier workers.
MONITOR = """
import os, resource, subprocess, sys, time
started = time.monotonic()
status = subprocess.call(sys.argv[1:])
print('CHILD', status, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
      'kiB', os.sched_getaffinity(0), round(time.monotonic()-started, 4), 's')
sys.exit(status)
"""


def paths(panel, folder):
    task, pairs, *_ = PANELS[panel]
    logs = folder / "logs"
    reports = folder / f"out/live/proc{panel}"
    return reports, {
        i: (
            logs / f"live-time{panel}-{task}-{i}.log",
            logs / f"live-jax{panel}-{task}-{i}.log",
            reports / f"jax-{i}.json",
        )
        for i in range(1, pairs + 1)
    }


def environment():
    env = os.environ.copy()
    for flag in (
        "CUDA_LAUNCH_BLOCKING",
        "JAX_DISABLE_JIT",
        "CUBECL_TRACE_GUARDS",
        "CUBECL_ENVIRONMENT",
        "MCTS_LIVE_VALUES_PATH",
    ):
        env.pop(flag, None)
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="2",
        XLA_FLAGS="--xla_gpu_deterministic_ops=true",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_PLATFORMS="cuda",
        JAX_ENABLE_X64="false",
    )
    return env


def rust(work, task, solo):
    mode = "solo" if solo else "timing"
    return [
        work / "worker",
        "--ignored",
        "--nocapture",
        "--test-threads=1",
        "--exact",
        f"dqn::rolling::timing::live_{mode}_{task}",
    ]


def invoke(command, work, log, values=None):
    env = environment()
    if values:
        env["MCTS_LIVE_VALUES_PATH"] = str(values)
    with log.open("xb") as out:
        proc = subprocess.run(
            [sys.executable, "-BS", "-c", MONITOR, *command],
            cwd=work,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    return proc.returncode


def anchor(values, anchors):
    anchors.mkdir()
    for task in live.CASES:
        path = anchors / f"{task}-59.json"
        log = anchors / f"{task}.log"
        code = invoke(rust(values, task, False), values, log, path)
        live.require(code == 0 and path.is_file(), f"anchor failed, see {log}")
        live.read_values(path, live.design(task))


def run(panel, work, anchors, folder):
    task, _, repeats, unroll, mode, tag = PANELS[panel]
    solo = tag == "SOLO"
    folder.mkdir()
    logs = folder / "logs"
    logs.mkdir()
    reports, names = paths(panel, folder)
    reports.mkdir(parents=True)
    path = anchors / f"{task}-59.json"
    live.read_values(path, live.design(task))
    script = "solo_jax.py" if solo else "live_jax.py"
    failed, sums = [], []
    for index, (rlog, jlog, out) in names.items():
        for arm in ("rust", "jax") if index % 2 else ("jax", "rust"):
            if arm == "rust":
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    values = path if solo else Path(tmp) / "values.json"
                    code = invoke(rust(work, task, solo), work, rlog, values)
                    live.require(code == 0 and values.is_file(), f"see {rlog}")
                    if not solo:
                        sha = live.digest(values.read_bytes())
                        live.require(
                            sha == live.digest(path.read_bytes()), "Rust drift"
                        )
                        sums.append(f"{sha}  values-{index}.json\n")
            else:
                cmd = [
                    sys.executable,
                    "-B",
                    script,
                    task,
                    out,
                    "--values",
                    path,
                    "--unroll",
                    str(unroll),
                    "--repeat",
                    str(repeats),
                ]
                if mode == "default":
                    cmd.append("--default-xla")
                code = invoke(cmd, work, jlog)
                live.require(code in (0, 1) and out.is_file(), f"see {jlog}")
                if code:
                    # Preserve failed comparisons and finish the predefined panel.
                    failed.append(index)
    if sums:
        (reports / "rust-values.sha256").write_text("".join(sums))
    return failed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    create = commands.add_parser(
        "anchor", help="export both Rust training trajectories"
    )
    create.add_argument("values", type=Path, help="tree staged with --mode values")
    measure = commands.add_parser("run", help="record a panel, preserving failures")
    measure.add_argument("panel", type=int, choices=PANELS)
    measure.add_argument("tree", type=Path, help="values tree for 61, solo otherwise")
    measure.add_argument("destination", type=Path)
    for command in (create, measure):
        command.add_argument("anchors", type=Path)
    args = cli.parse_args()
    anchors = args.anchors.resolve()
    if args.action == "anchor":
        anchor(args.values.resolve(strict=True), anchors)
        return 0
    failed = run(
        args.panel, args.tree.resolve(strict=True), anchors, args.destination.resolve()
    )
    if failed:
        print("Failed gate in pairs", failed, file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
