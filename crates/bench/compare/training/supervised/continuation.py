"""Run 1,090 continuous checked Adam updates on a supervised Rust export."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter_ns

import jax
import jax_peer as peer
import jaxlib
import numpy as np
from _fixture import SHAPES, check, fixture
from _review import score

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "crates/device/bench"))
from _isolated import accelerator, gpu_mib, peak_mib

GROUP = 32
INTERVALS = 34
CHECKS = (33, 129, 1089)


def flatten(parts):
    return np.concatenate([x.reshape(-1) for x in parts])


def snapshot(state, spec, evaluation, step, *, ordinary=False):
    """Read weights and Adam slots in the same order as control.unpack."""
    weights, first, second, clock = jax.device_get(state)
    check(int(clock) == step, "Adam clock drift")
    x, y = evaluation
    predictions = np.asarray(peer.control.infer(state[0], x))
    params = flatten(weights)
    moments = flatten((*first, *second))
    for array in (params, moments, predictions):
        check(
            array.dtype == np.float32 and np.isfinite(array).all(), "invalid snapshot"
        )
    metric = "mae" if spec["objective"] == "mse" else "accuracy"
    return {
        "step": step,
        "clock": None if ordinary else int(clock),
        "weights": params.tolist(),
        "moments": moments.tolist(),
        "scores": predictions.reshape(-1).tolist(),
        "quality": score(predictions, y, spec["objective"])[metric],
    }


def execute(data):
    spec = data["spec"]
    check(spec.get("group") is True, "expected a resident group")
    check(spec["objective"] in ("ce", "soft", "mse"), "expected a single objective")
    fingerprint, arrays = fixture(data)
    shape = next(name for name, dims in SHAPES.items() if dims == spec["shape"])
    peer.configure_jax(jax, cpu_async=False if data.get("backend") == "cpu" else None)
    check(not jax.config.jax_enable_x64, "expected f32 JAX")
    device = jax.devices()[0]
    check(
        device.platform
        == data.get("backend", device.platform)
        == jax.default_backend(),
        "wrong JAX device",
    )
    cuda = device.platform == "gpu"
    program = peer.prepare(spec, arrays, False, device)
    prefix = program.sequence[0]
    state, first = program.advance(program.initial(), prefix)
    # As in the Rust probe, setup starts with a completed ordinary update.
    # Compile the scan without spending another prefix or advancing the clock.
    start = perf_counter_ns()
    block = program.packed(1 + GROUP)
    scan = program.scan.lower(state, block).compile()
    setup_ns = perf_counter_ns() - start

    losses, times, checks = [first], [], []
    for _ in range(INTERVALS):
        start = perf_counter_ns()
        state, values = peer.advance_group(scan, state, block)
        times.append(perf_counter_ns() - start)
        losses.extend(values.tolist())
        if len(losses) in CHECKS:
            checks.append(snapshot(state, spec, arrays[3:], len(losses)))

    # Both probes sample device usage before resuming with the ordinary optimizer.
    resident = gpu_mib(os.getpid()) if cuda else None
    state, last = program.advance(state, prefix)
    losses.append(last)
    checks.append(snapshot(state, spec, arrays[3:], 1090, ordinary=True))
    return {
        "case": f"{spec['objective']}-{shape}",
        "shape": spec["shape"],
        "seed": spec["seed"],
        "rate": spec["rate"],
        "mode": "jax",
        "setup_ns": setup_ns,
        "times_ns": times,
        "gpu_mib": resident,
        "peak_kib": int(peak_mib() * 1024),
        "losses": losses,
        "checks": checks,
        "jax": {
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "backend": device.platform,
            "device": device.device_kind,
            "cuda": device.client.platform_version if cuda else None,
            "accelerator": accelerator(0) if cuda else None,
            "boundary": "group",
            "precision": jax.config.jax_default_matmul_precision,
            "checked_gradients": True,
            "powi": False,
            "jit": not jax.config.jax_disable_jit,
            "x64": jax.config.jax_enable_x64,
            "fixture": fingerprint,
        },
    }


if __name__ == "__main__":
    peer.control.emit(execute(json.loads(input())))
