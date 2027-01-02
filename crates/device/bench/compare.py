"""Verify the Rust table and recurrent kernels against JAX on the same roots.

Set PYTHONPATH=research/jax:examples/accelerator from the repository root.
Pass the compiled take_away binary, optionally with --weights from train_take_away.

Use --native-only with arbolearn_native for live Python rules on CPU. Both sides share the Rust search, so this route checks the rules, predictions, callback, and bindings.
The JAX route compares independent search implementations.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import take_away
from _timing import Comparisons, binary_times, p95, planning_reference

OUTPUTS = ("action", "visits", "value", "improved", "policy_value", "qvalues")
play = partial(take_away.play, double=True)


def measure(name, run, batch, budget, repeat):
    start = time.perf_counter()
    actual = run()
    print(f"{name} first call {(time.perf_counter() - start) * 1000:.3f} ms")
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        measured = run()
        times.append(time.perf_counter() - start)
        for before, after in zip(actual, measured, strict=True):
            np.testing.assert_array_equal(before, after)
        del measured
    elapsed = statistics.median(times)
    print(
        f"{name}, {batch} trees, {budget} visits each, median {elapsed * 1000:.3f} ms, "
        f"p95 {p95(times) * 1000:.3f} ms, {batch * budget / elapsed:.0f} visits/s",
        flush=True,
    )
    return actual, {name: elapsed, f"p95_{name}": p95(times)}


def jax_outputs(search, params, batch, budget, repeat):
    import jax
    import jax.numpy as jnp

    roots = take_away.predict(
        8 + jnp.arange(batch, dtype=jnp.int32) % 8,
        jnp.zeros(batch, jnp.int32),
        params=params,
        double=True,
    )
    key = jax.random.key(0)
    host = jax.device_get(roots)
    jax.block_until_ready((roots, key, params))

    def run(inputs):
        return jax.device_get(search(inputs, params, key, play, budget=budget))

    actual, times = measure("jax", lambda: run(roots), batch, budget, repeat)
    fresh, upload = measure(
        "jax with upload", lambda: run(jax.device_put(host)), batch, budget, repeat
    )
    for a, b in zip(actual, fresh, strict=True):
        np.testing.assert_array_equal(a, b)
    return actual._asdict(), times | upload


def native_outputs(network, batch, budget, repeat):
    model = take_away.callback_model([(8 + i, 0) for i in range(8)], weights=network)
    roots = [i % 8 for i in range(batch)]
    actual, times = measure(
        "native callback",
        lambda: model.search(roots, budget=budget),
        batch,
        budget,
        repeat,
    )
    return {name: getattr(actual, name) for name in OUTPUTS}, times


def require_finite(name, values):
    """Reject nulls, NaN, infinities, and wrong number types before comparing."""
    values = np.asarray(values)
    kinds = "iu" if name in {"action", "visits"} else "f"
    if values.dtype.kind not in kinds or not np.isfinite(values).all():
        raise ValueError(f"invalid {name} with dtype {values.dtype}")
    return values


def engines(cuda):
    for name in ("table", "recurrent"):
        yield name, "jax"
        if cuda is not None:
            yield name + " with upload", "jax with upload"


def compare(args, batch, outputs, pairs, summary):
    budget, repeat = args.budget, args.repeat
    actual, times = outputs(batch, budget, repeat)
    if set(actual) != set(OUTPUTS):
        raise ValueError("missing or unexpected search outputs")
    env = {**os.environ, "ARBOLEARN_DEVICE_JSON": "1", "ARBOLEARN_DEVICE_TIMINGS": "1"}
    env.pop("ARBOLEARN_DEVICE_WEIGHTS", None)
    env.pop("MCTS_DEVICE_WEIGHTS", None)
    if args.weights:
        env["ARBOLEARN_DEVICE_WEIGHTS"] = str(args.weights.resolve())
    rust = subprocess.run(
        [
            str(args.binary.resolve()),
            str(batch),
            str(budget),
            str(repeat),
            str(args.workers),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = rust.stderr.splitlines()
    for line in lines:
        if not line.startswith("timing="):
            print(line, file=sys.stderr)
    rust.check_returncode()
    elapsed = binary_times(
        lines,
        batch,
        budget,
        repeat,
        args.workers,
        args.cuda,
        required=(key for key, _ in engines(args.cuda)),
    )
    if times.keys() & elapsed.keys():
        raise ValueError("ambiguous reference timing")
    times.update(elapsed)
    rows = [json.loads(line) for line in rust.stdout.splitlines()]
    if len(rows) != batch:
        raise ValueError("missing rows from Rust")
    for name, values in actual.items():
        expected = require_finite(name, [row[name] for row in rows])
        values = require_finite(name, values)
        if values.shape != expected.shape:
            raise ValueError(
                f"unexpected {name} shape {values.shape}, expected {expected.shape}"
            )
        if name in {"action", "visits"}:
            np.testing.assert_array_equal(values, expected, err_msg=name)
        else:
            np.testing.assert_allclose(
                values, expected, rtol=0, atol=2e-6, equal_nan=False, err_msg=name
            )
    print(f"All six outputs matched across {batch} roots", flush=True)
    for engine, reference in pairs:
        summary.record(times, engine, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 256, 1024])
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--cuda", type=int, choices=(0,), help="use a CUDA take_away binary"
    )
    parser.add_argument(
        "--require-no-slower",
        action="store_true",
        help="check both Rust implementations against JAX at every batch size",
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="compare with live Python rules on arbolearn_native CPU search, without JAX",
    )
    args = parser.parse_args()
    if (
        min(*args.batches, args.repeat) < 1
        or not 0 <= args.budget < 2**31 - 1
        or args.repeat % 2 == 0
    ):
        parser.error(
            "use positive batch sizes, an int32 budget that leaves room for one more visit and positive odd repeats"
        )
    if args.workers < 1 or (args.cuda is not None and args.workers != 1):
        parser.error("use positive workers on CPU or one on CUDA")
    if args.require_no_slower and args.native_only:
        parser.error("--require-no-slower needs the JAX reference")
    network = take_away.load_weights(args.weights)
    model = "trained" if network is not None else "uniform"
    pairs = {}
    summary = Comparisons()
    with planning_reference(args):
        if args.native_only:
            outputs = partial(native_outputs, network)
            print(f"Reference from live Python rules, {model}", flush=True)
        else:
            from arbolearn_jax import search

            params = take_away.jax_params(network, double=True)
            outputs = partial(jax_outputs, search, params)
            print(f"Reference from JAX, {model}", flush=True)
            pairs = dict.fromkeys(engines(args.cuda), len(args.batches))
        for batch in args.batches:
            compare(args, batch, outputs, pairs, summary)
    summary.report()
    if args.require_no_slower and (failures := summary.regressions(pairs)):
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
