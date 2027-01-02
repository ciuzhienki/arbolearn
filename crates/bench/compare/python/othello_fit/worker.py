"""JAX side of the recorded Othello fit comparison.

Run with crates/bench/compare/{python,training} on PYTHONPATH. Standard output is a single JSON record, or one per group for an untimed --trace. The parent hashes the common input for both workers.
"""

import argparse
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path


def measure(model, steps, repeats, warmup_ms, *, profile=False):
    """Match the cold, wall-time warmup and timed fit phases of student.rs."""
    import numpy as np

    def sample():
        start = time.perf_counter_ns()
        params, losses = model.fit()
        elapsed = time.perf_counter_ns() - start
        if losses.shape != (steps,) or not np.isfinite(losses).all():
            raise ValueError("invalid student losses")
        return elapsed, params, losses

    first_fit_ns, initial, cold = sample()
    del initial
    spread = 0.0

    def repeat():
        nonlocal spread
        ns, params, losses = sample()
        spread = max(spread, float(np.max(np.abs(losses - cold))))
        return ns, params, losses

    warmups = 0
    start = time.perf_counter_ns()
    minimum = warmup_ms * 1_000_000
    while minimum and (warmups == 0 or time.perf_counter_ns() - start < minimum):
        repeat()
        warmups += 1
    warmup_ns = time.perf_counter_ns() - start if warmups else 0
    times = []
    stop = None
    params = None
    if profile:
        from control_profiling import profiler

        stop, _ = profiler()
    try:
        start_unix_ns = time.time_ns()
        for _ in range(repeats):
            # Only the final fit is exported. Drop the previous output before dispatch, including when recording resident process memory.
            del params
            ns, params, losses = repeat()
            times.append(ns)
        end_unix_ns = time.time_ns()
    finally:
        if stop is not None:
            stop()
    return params, {
        "first_fit_ns": first_fit_ns,
        "warmup_ms": warmup_ms,
        "warmup_ns": warmup_ns,
        "warmups": warmups,
        "times_ns": times,
        "start_unix_ns": start_unix_ns,
        "end_unix_ns": end_unix_ns,
        "repeat_loss_max_spread": spread,
        "losses": losses.tolist(),
    }


def run(args, output):
    import jax
    import replay_jax
    from training_record import BATCH, load

    from othello_fit import student

    start = time.perf_counter_ns()
    data = load(args.file)
    steps = len(data["policy_batches"])
    if steps == 0 or steps % args.group:
        raise ValueError("GROUP must evenly divide the positive number of steps")
    load_ns = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    if args.device == "cpu":
        jax.config.update("jax_platforms", "cpu")
    device = jax.devices()[0]
    if device.platform != args.device:
        raise ValueError(f"requested {args.device}, got {device.platform}")
    # Pgx may create arrays on import, so select the platform first.
    import othello_net

    print(f"jax={jax.__version__} device={device.device_kind}", file=sys.stderr)
    prepared, _, _ = student.prepare(othello_net, data)
    initial, _ = replay_jax.load_device_weights(data, "weights")
    model = student.Student(initial, prepared, data, args.group)
    # The model owns its grouped inputs. Do not also retain the unsplit device arrays or held-out rows throughout the memory measurement.
    del prepared, initial
    setup_ns = time.perf_counter_ns() - start

    workload = {
        "trainer": "JAX",
        "width": data["width"],
        "blocks": data["blocks"],
        "batch": BATCH,
        "steps": steps,
        "group_steps": args.group,
        "groups": steps // args.group,
        "separate_values": data["source"] != "roots",
        "augmentation": data.get("augmentation"),
        "rate": data["rate"],
        "epsilon": data["epsilon"],
    }
    if args.trace:
        for step, (weights, losses) in zip(
            range(args.group, steps + 1, args.group), model.trace(), strict=True
        ):
            row = dict(
                **workload, step=step, weights=weights.tolist(), losses=losses.tolist()
            )
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=output)
        return None

    final, timing = measure(
        model, steps, args.repeats, args.warmup_ms, profile=args.profile
    )
    if args.observe:
        print("fit-done", file=output, flush=True)
        if sys.stdin.readline().rstrip() != "audit":
            raise ValueError("missing student audit request")
    weights = student.export(final)
    first, first_step_loss = model.first()
    if abs(timing["losses"][0] - first_step_loss) > 2e-5 * (1 + abs(first_step_loss)):
        raise ValueError("independent and grouped first losses disagree")
    return dict(
        **workload,
        repeats=args.repeats,
        # A single batched device_get can move multiple group loss buffers.
        loss_reads=1,
        load_ns=load_ns,
        shared_setup_ns=setup_ns,
        capture_ns=0,
        setup_ns=setup_ns,
        first_step_loss=first_step_loss,
        first=first.tolist(),
        final=weights.tolist(),
        **timing,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("group", type=int)
    parser.add_argument("repeats", type=int, nargs="?", default=1)
    parser.add_argument("--warmup-ms", type=int)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    instrument = parser.add_mutually_exclusive_group()
    instrument.add_argument("--observe", action="store_true")
    instrument.add_argument("--profile", action="store_true")
    instrument.add_argument(
        "--trace", action="store_true", help="audit group endpoints without timing"
    )
    args = parser.parse_args(argv)
    if args.trace and (args.repeats != 1 or args.warmup_ms is not None):
        parser.error("--trace requires one fit without warmup")
    args.warmup_ms = args.warmup_ms or 0
    if args.profile and args.device != "gpu":
        parser.error("--profile requires CUDA")
    if args.group <= 0 or args.repeats <= 0 or args.warmup_ms < 0:
        parser.error("group and repeats must be positive, warmup nonnegative")
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        result = run(args, output)
    if result is not None:
        json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))
        print()


if __name__ == "__main__":
    main()
