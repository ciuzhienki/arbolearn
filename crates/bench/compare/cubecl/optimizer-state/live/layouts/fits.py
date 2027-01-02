#!/usr/bin/env python3
"""Print the commands that rerun the archived paired fit controls.

Run the output from the repository root on an exclusive GPU. BIN holds one q_control build per layout label in timings.csv. Nothing is executed or created here, so make OUT first.
"""

import argparse
import csv
import shlex
from pathlib import Path

CSV = "docs/performance/burn/profiling/a16-live-groups/layouts/controls/timings.csv"
UNSET = ("CUDA_LAUNCH_BLOCKING", "CUBECL_TRACE_GUARDS", "CUBECL_ENVIRONMENT")
UNSET += ("JAX_DISABLE_JIT",)
SETTINGS = Path(__file__).with_name("fits.csv")


def command(rows, settings, binaries, out):
    train = [r for r in rows if r["op"] == "train"]
    infer = next(r for r in rows if r["op"] == "infer")
    row = train[0]
    trial = row["trial"]
    jax = row["reference"] == "jax"
    env = ["env", *(x for name in UNSET for x in ("-u", name)), "JAX_ENABLE_X64=false"]
    if jax:
        env.extend(
            ("XLA_FLAGS=", "JAX_PLATFORMS=cuda", "XLA_PYTHON_CLIENT_PREALLOCATE=false")
        )
    args = [*env, "python3", "-B", "bench/compare/training/control.py"]
    args.append(binaries / row["candidate"])
    if jax:
        args += ["--jax-powi", "--jax-controls", "--jax-unroll", row["jax_unroll"]]
    else:
        args += ["--reference", binaries / row["reference"]]
    args += ["--cuda", "--engine", row["mode"], "--inference", infer["mode"]]
    args += ["--boundary", "fit"]
    if row["boundary"] != "fit":  # group(N) deferred
        width = row["boundary"].removeprefix("group(").removesuffix(") deferred")
        args += ["--group-steps", width, "--defer-losses"]
    args += ["--task", *dict.fromkeys(r["task"] for r in train)]
    for name in ("method", "seed", "steps", "batch", "hidden", "workers", "blocks"):
        args += ["--" + name, row[name]]
    args += ["--sync", settings["sync"], "--order-seed", settings["order_seed"]]
    args += ["--warmup", row["warmup"], "--warmup-ms", row["warmup_ms"]]
    args += ["--repeat", row["repeat"], "--infer-repeat", infer["repeat"]]
    args += ["--first-operation", row["first_op"], "--fresh-pairs", "--isolate-workers"]
    if settings["precondition_with_training"] == "True":
        args.append("--precondition-with-training")
    args += ["--gate", "--diagnostics", "--check-trace"]
    return shlex.join(map(str, [*args, "--json", out / f"{trial}.json"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trials", nargs="*", metavar="TRIAL", help="default: all")
    cli.add_argument("--bin", type=Path, required=True, help="directory of builds")
    cli.add_argument("--out", type=Path, required=True, help="report directory")
    cli.add_argument("--timings", type=Path, default=CSV, help="default: %(default)s")
    args = cli.parse_args()
    trials = {}
    with open(args.timings, newline="") as source:
        for row in csv.DictReader(source):
            trials.setdefault(row["trial"], []).append(row)
    with SETTINGS.open(newline="") as source:
        settings = list(csv.DictReader(source, strict=True))
    grid = {row["trial"]: row for row in settings}
    if (
        len(grid) != len(settings)
        or grid.keys() != trials.keys()
        or any(
            r["precondition_with_training"] not in {"True", "False"} for r in settings
        )
    ):
        cli.error("inconsistent trial settings")
    if unknown := set(args.trials) - trials.keys():
        cli.error("unknown trial: " + ", ".join(sorted(unknown)))
    for name in dict.fromkeys(args.trials or trials):
        print(command(trials[name], grid[name], args.bin, args.out))


if __name__ == "__main__":
    main()
