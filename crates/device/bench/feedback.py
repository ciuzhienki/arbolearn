"""Compare a complete control trajectory with JAX, checking every action.

Pass the path to the release feedback example. Choose JAX_PLATFORMS to
match the Rust build and add python/ to PYTHONPATH. No bindings needed.
Use one case per process to compare cold device setup and compilation.
"""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from _timing import milliseconds, p95
from affine import formula, inputs
from arbolearn_jax import Prediction, search


def build(initial, budget, turns):
    rows = len(initial)
    start = jax.device_put(initial)
    key = jax.random.key(0)
    jax.block_until_ready((key, start))

    def step(state, _):
        x, t = state.T
        logits = jnp.stack([x * 0.25, x * -0.25], axis=1)
        root = Prediction(
            state,
            jnp.zeros(rows, dtype=jnp.int32),
            (t * 0.25)[:, None],
            jnp.ones_like(logits, dtype=bool),
            jnp.exp(logits - logits.max(1, keepdims=True)),
        )
        action = search(root, None, key, formula, budget=budget, max_depth=24).action
        child = formula(None, key, state, action).child
        return child.state, action

    @jax.jit
    def plan(initial):
        return jax.lax.scan(step, initial, None, length=turns)[1]

    return lambda: jax.device_get(plan(start))


def measure(binary, repeat, rows, budget, turns):
    args = [str(binary), str(rows), str(budget), str(turns), str(repeat)]
    data = json.loads(subprocess.check_output(args, text=True))
    initial = inputs(rows)
    setup, run = milliseconds(lambda: build(initial, budget, turns))
    device = jax.devices()[0]
    if (data["backend"] == "cuda") != (device.platform == "gpu"):
        raise ValueError(
            f"Rust {data['backend']} and JAX {device} need the same device"
        )
    expected = np.array(data.pop("actions")).reshape(turns, rows)
    first, got = milliseconds(run)
    np.testing.assert_array_equal(got, expected, err_msg=f"{rows=} {budget=} {turns=}")
    samples = []
    for _ in range(repeat):
        elapsed, got = milliseconds(run)
        np.testing.assert_array_equal(got, expected)
        samples.append(elapsed)
    native = data.pop("warm_ms")
    return {
        **data,
        "matched": expected.size,
        "repeat": repeat,
        "rust_ms": statistics.median(native),
        "rust_p95_ms": p95(native),
        "rust_first_call_ms": data["first_ms"] - data["setup_ms"],
        "jax_setup_ms": setup,
        "jax_first_ms": first,
        "jax_setup_first_ms": setup + first,
        "jax_ms": statistics.median(samples),
        "jax_p95_ms": p95(samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--case",
        type=int,
        nargs=3,
        action="append",
        metavar=("ROWS", "VISITS", "TURNS"),
    )
    parser.add_argument("--repeat", type=int, default=21)
    args = parser.parse_args()
    if args.repeat <= 0:
        parser.error("expected positive repeats")
    jax.config.update("jax_enable_x64", True)
    cases = args.case or [(32, 8, 16), (256, 32, 8), (4096, 16, 8)]
    for index, case in enumerate(cases):
        if case[0] <= 0 or case[1] < 0 or case[2] <= 0:
            parser.error("expected positive rows and turns and nonnegative visits")
        result = measure(args.binary.resolve(strict=True), args.repeat, *case)
        if index == 0:
            print(jax.__version__, jax.devices()[0], flush=True)
        result["first_jax_case"] = index == 0
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
