"""Common workload and process constraints for the affine CPU probes."""

import argparse
import os
import sys
from pathlib import Path


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--bench", type=Path, default=Path("crates/device/bench"))
    cli.add_argument(
        "--control", type=Path, required=True, help="release pip --target directory"
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cpu", type=int, help="logical CPU, default first allowed")
    cli.add_argument("--seed", type=int, default=20261227)
    return cli


def prepare(cli, args, names):
    """Pin before importing either engine. Spawned workers inherit this mask."""
    if not sys.platform.startswith("linux"):
        cli.error("requires Linux CPU affinity")
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if args.cpu is None else args.cpu
    if cpu not in allowed:
        cli.error("requested CPU is unavailable")
    os.sched_setaffinity(0, [cpu])
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "1"
    args.control = args.control.resolve(strict=True)
    sys.path.insert(0, str(args.bench.resolve(strict=True)))
    from _regression.workloads import ALL_CASES

    if len(set(names)) != len(names) or any(
        name not in ALL_CASES or not ALL_CASES[name].is_affine for name in names
    ):
        cli.error(
            "select unique affine cases from crates/device/bench/_regression/workloads.py"
        )
    return [cpu], {name: ALL_CASES[name] for name in names}


def check_bytes(reference, arrays, label):
    """All six native columns must retain their exact dtype, shape and bytes."""
    from regression import same_output

    if not all(same_output(x, y) for x, y in zip(reference, arrays, strict=True)):
        raise ValueError(f"output bytes differ in {label}")
