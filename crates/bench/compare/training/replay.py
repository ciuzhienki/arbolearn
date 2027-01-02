"""Check a Burn Othello training run against JAX or Rust, or its record against NumPy alone.

JAX repeats the fit with the same weights, data, and batches. NumPy replays the boards, checks the data and initial losses, and grades the final weights without training. Rust refits the record with the binary at `--runner`, without loading JAX or NumPy, and reports its statistics on stderr. Run with `PYTHONPATH=crates/bench/compare/python`. Each line has the form `key=value`.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import training_objective as objective


def same_file(left, right):
    if left.resolve() == right.resolve():
        return True
    return left.exists() and right.exists() and left.samefile(right)


def write_warm(directory, weights):
    """Keep the original run order for --sweep-training --checkpoints."""
    directory.mkdir()
    for index, flat in enumerate(weights, 1):
        path = directory / f"fit-{index:06d}.json"
        with path.open("x") as out:
            json.dump(flat, out, allow_nan=False, separators=(",", ":"))
            out.write("\n")


def cosine_rates(steps, count, end, start=0.001):
    """Independent host reference. The JAX scan indexes these rates by step."""
    if not 2 <= count <= steps or not 0 < end <= start:
        raise ValueError("invalid cosine tail for this many updates")
    tail = (
        end + (start - end) * (1 + math.cos(math.pi * (i / (count - 1)))) * 0.5
        for i in range(1, count - 1)
    )
    return (start,) * (steps - count + 1) + tuple(tail) + (end,)


def validate_rate(top, warmup):
    """Match positive platform-sized counts and round-to-nearest f32 endpoints."""
    if warmup is not None and not 1 <= warmup <= 2 * sys.maxsize + 1:
        raise ValueError("--warmup expects a positive update count")
    if not 2**-150 < top / (warmup or 1) or not top < 2**128 - 2**103:
        raise ValueError("rate outside float32")


def refit_rates(steps, initial, peak=None, warmup=None, cosine=None):
    """Build a complete refit schedule independently of the packed Rust trainer."""
    if peak is None and warmup is None and cosine is None:
        return None
    top = initial if peak is None else peak
    validate_rate(top, warmup)
    head = warmup or 0
    tail = 0 if cosine is None else cosine[0]
    if steps < 1 or head + tail > steps:
        raise ValueError("warmup and decay exceed the number of updates")
    start = tuple(
        top / head if i == 1 else top * (i / head) for i in range(1, head + 1)
    )
    if cosine is None:
        return start + (top,) * (steps - head)
    return start + cosine_rates(steps - head, *cosine, top)


def average_mask(steps, count, interval):
    """Select post-update iterates from the end, independently of Rust."""
    if min(count, interval) < 1 or steps <= (count - 1) * interval:
        raise ValueError("invalid averaging schedule for this many updates")
    keep = set(range(steps - 1, -1, -interval)[:count])
    return tuple(i in keep for i in range(steps))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu", "numpy", "rust"),
        required=True,
        help="JAX platform for the second fit, numpy to check the record without JAX, or rust to refit with --runner",
    )
    objective.add_arguments(parser)
    parser.add_argument(
        "--policy-decay",
        type=float,
        help="decoupled policy weight decay during the full refit",
    )
    parser.add_argument(
        "--peak-rate", type=float, help="change the peak learning rate of the refit"
    )
    parser.add_argument(
        "--warmup", type=int, help="updates to increase the rate linearly to its peak"
    )
    parser.add_argument(
        "--cosine",
        nargs=2,
        metavar=("UPDATES", "FINAL_RATE"),
        help="decay the final updates of the second fit in Rust or JAX",
    )
    parser.add_argument("--precision", choices=("default", "highest"))
    parser.add_argument(
        "--combine",
        action="store_true",
        help="combine the policy and value inputs into one JAX convolution batch",
    )
    parser.add_argument(
        "--stepwise",
        action="store_true",
        help="dispatch a compiled JAX step for each batch instead of one scan",
    )
    parser.add_argument(
        "--prebatch",
        action="store_true",
        help="materialize float32 JAX training batches before timing, as in packed Rust",
    )
    timer = parser.add_mutually_exclusive_group()
    timer.add_argument(
        "--time-loss",
        action="store_true",
        help="time a device fit with final parameter validation and all losses read on the host",
    )
    timer.add_argument(
        "--time-host",
        action="store_true",
        help="include weight upload, Adam initialization, and loss and weight download in JAX fit timings",
    )
    parser.add_argument(
        "--adam-default",
        action="store_true",
        help="control run using the JAX optimizer default instead of the recorded epsilon",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="compare a single scan with jitted steps and per-step loss readback",
    )
    parser.add_argument("--export", type=Path, help="refitted weights in Burn order")
    parser.add_argument(
        "--export-warm",
        type=Path,
        help="new directory for every JAX weight vector after the cold fit, in run order",
    )
    parser.add_argument(
        "--export-first",
        type=Path,
        help="write one JAX update at the recorded rate for the Rust gradient audit",
    )
    parser.add_argument(
        "--export-gradient",
        type=Path,
        help="write the first JAX batch gradient in Burn order for the Rust audit",
    )
    rust = parser.add_argument_group("rust", "omitted options use the runner defaults")
    rust.add_argument("--runner", type=Path, help="path to the othello binary")
    rust.add_argument("--backend", choices=("burn", "packed"))
    rust.add_argument("--repeat", type=int)
    rust.add_argument(
        "--math",
        choices=(
            "fma",
            "tf32",
            "fma-auto",
            "tf32-auto",
            "winograd",
            "winograd-rows",
            "winograd-tiles",
            "fma-board",
        ),
    )
    rust.add_argument("--require-exact", action="store_true")
    parser.add_argument(
        "--average",
        nargs=2,
        type=int,
        metavar=("COUNT", "INTERVAL"),
        help="average equally spaced final iterates of the Rust or JAX fit",
    )
    args = parser.parse_args(argv)
    for name, path in (("input", args.file), ("runner", args.runner)):
        if args.export and path and same_file(args.export, path):
            parser.error(f"--export would overwrite the {name}")
    if args.export_warm:
        if args.device not in ("cpu", "gpu"):
            parser.error("--export-warm needs a JAX fit")
        directory = args.export_warm.resolve()
        if directory.exists() or args.export_warm.is_symlink():
            parser.error("--export-warm expects a new directory")
        for path in (args.export, args.export_first, args.export_gradient):
            if path and path.resolve().is_relative_to(directory):
                parser.error("--export-warm would conflict with another export")
    occupied = [("input", args.file), ("final weights", args.export)]
    for flag, output in (
        ("--export-first", args.export_first),
        ("--export-gradient", args.export_gradient),
    ):
        if output:
            if args.device not in ("cpu", "gpu"):
                parser.error(f"{flag} needs a JAX fit")
            for name, path in occupied:
                if path and same_file(output, path):
                    parser.error(f"{flag} would overwrite the {name}")
            occupied.append((flag, output))
    if args.device in ("numpy", "rust") and (
        args.adam_default or args.profile or args.precision is not None
    ):
        parser.error("--precision, --adam-default, and --profile need a JAX fit")
    args.precision = args.precision or "default"
    if args.device not in ("cpu", "gpu") and (
        args.combine
        or args.time_host
        or args.time_loss
        or args.prebatch
        or args.stepwise
    ):
        parser.error(
            "--combine, --stepwise, --prebatch, --time-loss and --time-host require a JAX fit"
        )
    if args.device == "numpy" and args.export:
        parser.error("--export requires a fit with --device cpu, gpu, or rust")
    targets_changed = objective.validate(parser, args)
    peak = args.peak_rate if args.peak_rate is not None else 0.001
    if args.peak_rate is not None or args.warmup is not None:
        if args.device == "numpy":
            parser.error("--warmup and --peak-rate need a second fit")
        try:
            validate_rate(peak, args.warmup)
        except ValueError as e:
            parser.error(str(e))
    if args.policy_decay is not None:
        if args.device == "numpy":
            parser.error("--policy-decay needs a second fit")
        d = args.policy_decay
        if d != 0 and not 2**-150 < d < 2**128 - 2**103:
            parser.error("--policy-decay expects a nonnegative float32 coefficient")
    if args.cosine is not None:
        if args.device == "numpy":
            parser.error("--cosine needs a second fit")
        try:
            count, end = int(args.cosine[0]), float(args.cosine[1])
        except ValueError:
            parser.error("--cosine expects UPDATES and FINAL_RATE")
        # Half the least positive f32 rounds to zero.
        if not 2 <= count <= 2 * sys.maxsize + 1 or not 2**-150 < end <= peak:
            parser.error("invalid --cosine update count or final rate")
        args.cosine = count, end
    if args.average:
        if args.device == "numpy":
            parser.error("--average needs a second fit")
        if min(args.average) < 1:
            parser.error("--average expects two positive integers")
    if args.device == "rust":
        if (
            targets_changed
            or args.cosine
            or args.average
            or args.warmup
            or args.peak_rate
            or args.policy_decay is not None
        ) and (args.require_exact or args.backend == "burn"):
            parser.error(
                "student options require packed training without --require-exact"
            )
        if args.repeat is not None and args.repeat <= 0:
            parser.error("--repeat must be positive")
        if args.backend == "burn" and args.math:
            parser.error("--math requires the packed CUDA backend")
        if args.runner is None or not args.runner.is_file():
            parser.error("--device rust needs --runner with the path to a binary")
    elif (
        args.runner
        or args.backend
        or args.repeat is not None
        or args.math
        or args.require_exact
    ):
        parser.error(
            "--runner, --backend, --repeat, --math, and --require-exact need --device rust"
        )
    return args


def parse_weights(output):
    """Read one line holding a nonempty JSON array of finite numbers."""
    if len(output.splitlines()) != 1:
        raise ValueError("expected one line")
    weights = json.loads(output, parse_int=float)
    if not isinstance(weights, list) or not weights:
        raise ValueError("expected a nonempty array")
    if not all(isinstance(x, float) and math.isfinite(x) for x in weights):
        raise ValueError("expected finite numbers")
    return weights


def rust_command(args):
    # Absolute paths prevent a PATH lookup and keep a leading dash from becoming an option.
    command = [args.runner.absolute(), "--refit-training", args.file.absolute()]
    for name in ("backend", "repeat", "math", *objective.KEYS):
        value = getattr(args, name)
        if value is not None:
            command += ["--" + name.replace("_", "-"), str(value)]
    if args.peak_rate is not None:
        command.extend(["--peak-rate", str(args.peak_rate)])
    if args.policy_decay is not None:
        command.extend(["--policy-decay", str(args.policy_decay)])
    if args.warmup is not None:
        command.extend(["--warmup", str(args.warmup)])
    if args.cosine:
        command.extend(["--cosine", *map(str, args.cosine)])
    if args.average:
        command.extend(["--average", *map(str, args.average)])
    if args.require_exact:
        command.append("--require-exact")
    return command


def run_rust(args):
    command = rust_command(args)
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, check=False)
    except OSError as error:
        sys.exit(f"cannot start the runner: {error}")
    if result.returncode:
        sys.exit(f"the runner failed with status {result.returncode}")
    try:
        weights = parse_weights(result.stdout)
    except ValueError as error:
        sys.exit(f"invalid weights from the runner: {error}")
    print(f"device=rust\nweights={len(weights)}")
    if args.export:
        # Keep the previous file intact until all numbers have been checked.
        with args.export.open("w", encoding="utf-8") as out:
            json.dump(weights, out, allow_nan=False, separators=(",", ":"))
            out.write("\n")
        print(f"export={args.export}")


def main(argv=None):
    args = parse_args(argv)
    # Load one backend only. The NumPy check must start without JAX or Pgx, and Rust without all three.
    if args.device == "rust":
        run = run_rust
    elif args.device == "numpy":
        from replay_numpy import run
    else:
        from replay_jax import run
    run(args)


if __name__ == "__main__":
    main()
