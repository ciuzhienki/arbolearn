"""Run paired continuing learners as fresh processes on the same A16."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
CASES = ("ce-odd", "mse-wide", "soft-tiny")
PEER = HERE.parents[4] / "training/supervised/continuation.py"
TEST = "supervised::tests::labelled::timing::publication"


class Design(NamedTuple):
    modes: tuple[str, str]
    seed: int
    directory: Path

    @property
    def protocol(self):
        # The JAX registration is preserved verbatim as a raw text artifact.
        return self.directory / (
            "protocol.txt" if "jax" in self.modes else "protocol.md"
        )


PUBLICATION = Design(("once", "each"), 8101, HERE)
WINDOW = Design(("window", "once"), 8201, HERE / "window")
JAX = Design(("window", "jax"), 8301, HERE / "jax")
BOUND = Design(("bound", "window"), 8401, HERE / "bound")


def choices(parser, *, with_peer=False):
    parser.set_defaults(study=PUBLICATION)
    group = parser.add_mutually_exclusive_group()
    for study in (WINDOW, BOUND, JAX) if with_peer else (WINDOW, BOUND):
        left, right = study.modes
        group.add_argument(
            "--" + study.directory.name,
            action="store_const",
            dest="study",
            const=study,
            help=f"compare {left} with {right}",
        )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def orders(study=PUBLICATION):
    rng = random.Random(study.seed)
    positions = {case: rng.sample(range(12), k=6) for case in CASES}
    for i in range(12):
        for case in rng.sample(CASES, k=3):
            modes = list(study.modes)
            if i not in positions[case]:
                modes.reverse()
            yield {"case": case, "seed": study.seed + i, "order": modes}


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def paired_command(worker, env, path, log):
    if env["MCTS_MODE"] == "jax":
        with path.open("rb") as data, Path(env["MCTS_REPORT"]).open("xb") as out:
            return subprocess.run(
                [sys.executable, "-B", PEER],
                env=dict(
                    env,
                    JAX_PLATFORMS="cuda",
                    JAX_ENABLE_X64="false",
                    JAX_ENABLE_COMPILATION_CACHE="false",
                    XLA_PYTHON_CLIENT_PREALLOCATE="false",
                ),
                stdin=data,
                stdout=out,
                stderr=log,
                timeout=120,
                check=False,
            ).returncode
    return subprocess.run(
        [worker, "--ignored", "--exact", TEST, "--test-threads=1"],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=90,
        check=False,
    ).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    choices(parser, with_peer=True)
    parser.add_argument("--smoke", action="store_true", help="one dry run per case")
    args = parser.parse_args()
    if args.smoke and args.study != JAX:
        parser.error("--smoke requires --jax")
    worker = args.worker.resolve(strict=True)
    directory = args.output.resolve()
    protocol = args.study.protocol
    expected = protocol.with_suffix(".sha256").read_text()
    if expected.split() != [digest(protocol), protocol.name]:
        parser.error("changed protocol")
    gpu = command(
        "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"
    )
    if not gpu.startswith("NVIDIA A16,") or "\n" in gpu:
        parser.error("expected a single A16")
    if any(
        key in os.environ
        for key in (
            "CUDA_LAUNCH_BLOCKING",
            "CUBECL_TRACE_GUARDS",
            "MCTS_EXPORT",
            "MCTS_WINDOW_LAYOUT",
            "MCTS_WINDOW_PROFILE",
        )
    ):
        parser.error("disable launch blocking and tracing")
    devices = command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader")
    if devices:
        parser.error("another GPU process is active")
    directory.mkdir()
    identity = digest(worker)
    (directory / "protocol.sha256").write_text(expected)
    (directory / "worker.sha256").write_text(f"{identity}  worker\n")
    versions = [gpu, command("rustc", "-V"), "burn 0.22.1", "profile-rolling,cube-blas"]
    (directory / "versions.txt").write_text("\n".join(versions) + "\n")
    jobs = list(orders(args.study))
    if args.smoke:
        jobs = [dict(job, seed=8015) for job in jobs[:3]]
    with (directory / "orders.jsonl").open("x") as manifest:
        for job in jobs:
            print(json.dumps(job), file=manifest)
    if args.study == JAX:
        (directory / "peer.sha256").write_text(f"{digest(PEER)}  continuation.py\n")
    errors = []
    for job in jobs:
        case, seed = job["case"], job["seed"]
        path = directory / f"{case}-{seed}-fixture.json"
        common = dict(
            os.environ, MCTS_CASE=case, MCTS_SEED=str(seed), MCTS_TEST_CUDA="1"
        )
        if args.study == JAX:
            env = dict(common, MCTS_MODE="window", MCTS_EXPORT=str(path))
            with path.with_suffix(".log").open("xb") as log:
                rc = paired_command(worker, env, path, log)
            if rc or not path.stat().st_size:
                raise ValueError(f"fixture export failed for {case}-{seed}")
        for mode in job["order"]:
            key = f"{case}-{seed}-{mode}"
            out = directory / key
            env = dict(
                common,
                MCTS_MODE=mode,
                MCTS_REPORT=str(out.with_suffix(".json")),
            )
            with out.with_suffix(".log").open("xb") as stream:
                try:
                    status = paired_command(worker, env, path, stream)
                except subprocess.TimeoutExpired:
                    status = 124
            out.with_suffix(".exit").write_text(f"{status}\n")
            if (
                status
                or not out.with_suffix(".json").is_file()
                or not out.with_suffix(".json").stat().st_size
            ):
                errors.append(key)
            print(time.strftime("%H:%M:%S"), key, status, flush=True)
    if identity != digest(worker):
        raise ValueError("worker changed during the run")
    if errors:
        raise ValueError(f"incomplete workers: {errors}")


if __name__ == "__main__":
    main()
