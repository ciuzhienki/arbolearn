"""Compare peak resident memory for two paths to the same single-precision table.

Run each build in a separate process. Include immutable Python snapshots and the
input arrays. Verify a search after collecting the peak for the model build.
Use --source callback to start from one row and explore the same graph with
vectorized transitions. The two callback paths both validate float64 predictions.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time


def callback(rows, width, dtype):
    import numpy as np
    from arbolearn_native import ArrayPrediction, ArrayTransition, Recurrent

    def predict(state):
        n = len(state)
        priors = np.full((n, width), 2.0, dtype)
        priors[:, ::3] = 1.0
        return ArrayPrediction(
            state,
            np.zeros(n, np.uint32),
            np.full((n, 1), 0.1, dtype),
            np.ones((n, width), bool),
            priors,
        )

    def expand(batch):
        child = (batch.state * width + batch.action.astype(np.int64)) % rows
        reward = np.where(batch.action % 2 == 0, 0.25, -0.125).astype(dtype)[:, None]
        return ArrayTransition(predict(child), reward, np.full(len(child), 0.9, dtype))

    return Recurrent.from_columns(predict(np.zeros(1, np.int64)), expand, cache=True)


def columns(rows, width, dtype):
    import numpy as np

    shape = rows, width
    child = np.arange(rows * width, dtype=np.uint32).reshape(shape)
    child %= rows
    priors = np.full(shape, 2.0, dtype)
    priors[:, ::3] = 1.0
    reward = np.full((*shape, 1), 0.25, dtype)
    reward[:, 1::2, :] = -0.125
    return {
        "player": np.full(rows, 0, np.uint32),
        "value": np.full((rows, 1), 0.1, dtype),
        "legal": np.ones(shape, bool),
        "child": child,
        "priors": priors,
        "reward": reward,
        "discount": np.full(shape, 0.9, dtype),
    }


def measure(rows, width, dtype, method, source, batch_limit):
    import resource

    from arbolearn_native import F32Table, Table

    def peak():
        # ru_maxrss is bytes on macOS and KiB on Linux.
        scale = 1024 * 1024 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale

    inputs = (columns if source == "columns" else callback)(rows, width, dtype)
    before = peak()
    start = time.perf_counter_ns()
    if source == "callback":
        if method == "direct":
            table = inputs.materialize_f32(rows, batch_limit=batch_limit)
        else:
            table = inputs.materialize(rows, batch_limit=batch_limit).to_f32()
    elif method == "direct":
        table = F32Table.from_columns(**inputs)
    else:
        table = Table.from_columns(**inputs).to_f32()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    after = peak()
    report = table.search([0, rows // 2, rows - 1], budget=13, max_depth=4, seed=7)
    return before, after, elapsed, report


def compare(args, dtype):
    samples = {"converted": [], "direct": []}
    reference = None
    python = [sys.executable]
    if sys.flags.no_site:
        python.append("-S")
    cmd = [*python, __file__, "--rows", str(args.rows), "--width", str(args.width)]
    cmd.extend(["--source", args.source, "--batch-limit", str(args.batch_limit)])
    for turn in range(args.repeat):
        order = list(samples)
        if turn % 2:
            order.reverse()
        for method in order:
            output = subprocess.check_output(
                [*cmd, "--child", method, "--dtype", dtype]
            )
            start, peak, elapsed, report = json.loads(output)
            if reference is None:
                reference = report
            elif report != reference:
                raise AssertionError(f"{dtype} search differs after {method} packing")
            samples[method].append((start, peak, elapsed))
    for method, results in samples.items():
        start, peak, elapsed = map(statistics.median, zip(*results, strict=True))
        print(
            f"{args.source} {dtype} {method}, {args.rows} states, {args.width} slots, "
            f"median peak {start:.1f} MiB before and {peak:.1f} MiB after, "
            f"median build {elapsed:.3f} ms",
            flush=True,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=int, default=65_536)
    cli.add_argument("--width", type=int, default=32)
    cli.add_argument("--repeat", type=int, default=5)
    cli.add_argument("--source", choices=("columns", "callback"), default="columns")
    cli.add_argument("--batch-limit", type=int, default=1024)
    cli.add_argument("--dtype", choices=("float32", "float64"))
    cli.add_argument("--child", choices=("converted", "direct"), help=argparse.SUPPRESS)
    args = cli.parse_args()
    if sys.platform not in ("linux", "darwin"):
        cli.error("use Linux or macOS to measure peak RSS")
    if min(args.rows, args.width, args.repeat) < 1 or args.rows * args.width >= 2**31:
        cli.error("expected positive sizes and fewer than 2**31 slots")
    if args.source == "callback" and (args.width < 2 or args.batch_limit < 1):
        cli.error("callback needs at least two slots and a positive batch limit")
    if args.child:
        print(
            json.dumps(
                measure(
                    args.rows,
                    args.width,
                    args.dtype,
                    args.child,
                    args.source,
                    args.batch_limit,
                )
            )
        )
    else:
        for dtype in [args.dtype] if args.dtype else ["float32", "float64"]:
            compare(args, dtype)


if __name__ == "__main__":
    main()
