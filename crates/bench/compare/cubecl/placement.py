"""Compare CubeCL client and device service placement on two Linux CPUs.

Run the same CUDA q_control executable in isolated workers. The Rust side
separates the client and DSD threads. The reference shares one CPU or keeps
the inherited masks. Placement starts after setup and before initial warmup.
"""

import argparse
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import control


def place(worker, name, *, client, pair):
    """Return the observed masks, client first and then services by thread ID."""
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 2:
        raise RuntimeError("placement requires two allowed CPUs")
    services = sorted(
        int(tid)
        for tid, thread in control.scheduling(worker).items()
        if thread.name.startswith("DSD-")
    )
    if not services or worker.pid in services:
        raise RuntimeError("expected DSD- threads distinct from the worker client")
    tids = [worker.pid, *services]

    def masks():
        return [sorted(os.sched_getaffinity(tid)) for tid in tids]

    expected = [cpus] * len(tids)
    if masks() != expected:
        raise RuntimeError("client and DSD threads must inherit the same two CPUs")
    mode = "separate" if name == "rust" else pair
    if mode != "default":
        service = 1 - client if mode == "separate" else client
        expected = [[cpus[client]]] + [[cpus[service]]] * len(services)
        for tid, mask in zip(tids, expected, strict=True):
            os.sched_setaffinity(tid, mask)
    observed = masks()
    if observed != expected:
        raise RuntimeError(
            f"{name} affinity mismatch, expected {expected}, got {observed}"
        )
    return {
        "affinity": {name: observed},
        "placement": {name: {"mode": mode, "client_index": client}},
    }


def options(argv=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog=(
            "Put the executable first, then append control.py options such as "
            "--task, --blocks, --repeat, --warmup-ms and --json. "
            "Uses graph inference and --order-seed 76210 by default. "
            "Both gates are disabled for this diagnostic."
        ),
    )
    cli.add_argument("program", help="release build of q_control")
    cli.add_argument(
        "--client",
        type=int,
        choices=(0, 1),
        required=True,
        help="index into the sorted pair of allowed CPUs",
    )
    cli.add_argument(
        "--pair",
        choices=("together", "default"),
        required=True,
        help="reference placement for the same binary and engine",
    )
    cli.add_argument(
        "--engine", choices=("burn", "graph", "gradient", "rolling"), default="burn"
    )
    local, rest = cli.parse_known_args(argv)
    args = control.options(
        [
            local.program,
            "--reference",
            local.program,
            "--engine",
            local.engine,
            "--cuda",
            "--workers",
            "2",
            "--isolate-workers",
            "--diagnostics",
            "--inference",
            "graph",
            "--order-seed",
            "76210",
            *rest,
        ]
    )
    if args.gate or args.policy_gate:
        cli.error("placement diagnostics cannot use --gate or --policy-gate")
    if (
        args.workers != 2
        or not args.isolate_workers
        or args.reference != args.program
        or args.engine != local.engine
        or args.reference_engine not in (None, args.engine)
        or args.inference != "graph"
        or args.reference_inference not in (None, args.inference)
    ):
        cli.error(
            "use one binary and engine, graph inference and two CPUs with isolated workers"
        )
    return args, partial(place, client=local.client, pair=local.pair)


def main(argv=None):
    args, prepare = options(argv)
    return control.execute(args, prepare_worker=prepare)


if __name__ == "__main__":
    sys.exit(main())
