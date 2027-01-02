"""Rebuild fixed-replay workers in an isolated target and measure the same histories."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = "profile-graph,resident,cube-adam,cube-root,cube-loss"
ARMS = {
    "stock": BASE,
    "linear": BASE + ",cube-linear",
    "blas": BASE + ",cube-blas",
    "lt": BASE + ",cube-lt",
}
TASKS = ("lake", "cliff", "inventory")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def call(out, name, command, *, timeout=1200):
    command = [str(arg) for arg in command]
    start = time.monotonic_ns()
    status = None
    print(f"Starting {name}", flush=True)
    try:
        with (out / f"{name}.log").open("xb") as log:
            child = subprocess.run(
                command,
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                timeout=timeout,
            )
            status = child.returncode
    finally:
        elapsed = time.monotonic_ns() - start
        event = {"name": name, "ns": elapsed, "exit": status, "command": command}
        with (out / "steps.jsonl").open("a") as stream:
            print(json.dumps(event), file=stream)
        print(f"Finished {name} in {elapsed / 1e9:.2f} s with {status}", flush=True)
    return status == 0


def build(out, target, arms):
    compiled = {}
    for arm in arms:
        command = [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            "crates/burn/Cargo.toml",
            "--example",
            "q_control",
            "--target-dir",
            target,
            "--no-default-features",
            "--features",
            ARMS[arm],
        ]
        if not call(out, "build-" + arm, command):
            raise RuntimeError(f"could not build {arm}")
        program = target / arm
        shutil.copy2(target / "release/examples/q_control", program)
        compiled[arm] = sha(program)
    (out / "programs.json").write_text(json.dumps(compiled, indent=2))


def measure(
    out,
    program,
    name,
    *,
    steps=64,
    batch=64,
    hidden=64,
    seeds=(41,),
    method="double",
    repeat=21,
    blocks=12,
    extra=(),
):
    command = [
        sys.executable,
        "-B",
        HERE.parent / "control.py",
        program,
        "--cuda",
        "--workers",
        2,
        "--engine",
        "graph",
        "--inference",
        "graph",
        "--task",
        *TASKS,
        "--method",
        method,
        "--seed",
        *seeds,
        "--steps",
        steps,
        "--batch",
        batch,
        "--hidden",
        hidden,
        "--blocks",
        blocks,
        "--repeat",
        repeat,
        "--json",
        out / f"{name}.json",
        *extra,
    ]
    return call(out, name, command, timeout=2400)


def develop(out, target):
    build(out, target, ARMS)
    failures = []
    for i, arm in enumerate((*ARMS, "stock")):
        name = f"d{i}-{arm}"
        if not measure(out, target / arm, name):
            failures.append(name)
    if failures:
        raise RuntimeError(f"incomplete comparisons {failures}")


def setup(out, target):
    out.mkdir(parents=True)
    target.mkdir(parents=True, exist_ok=True)
    env = {
        name: os.getenv(name)
        for name in (
            "CUDARC_CUDA_VERSION",
            "CUDA_PATH",
            "CARGO_BUILD_JOBS",
            "XLA_FLAGS",
            "CARGO_PROFILE_RELEASE_CODEGEN_UNITS",
            "XLA_PYTHON_CLIENT_PREALLOCATE",
        )
    }
    (out / "settings.json").write_text(json.dumps(env, indent=2))
    for name, command in (
        ("rustc", ["rustc", "-vV"]),
        (
            "device",
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
        ),
        ("packages", [sys.executable, "-m", "pip", "list", "--format=json"]),
    ):
        if not call(out, name, command):
            raise RuntimeError(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    out, target = args.out.resolve(), args.target.resolve()
    setup(out, target)
    develop(out, target)
