"""Isolate Adam correction arithmetic in the existing supervised JAX peer."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[7] / "training/supervised"))
from continuation import (
    CHECKS,
    GROUP,
    INTERVALS,
    SHAPES,
    check,
    fixture,
    jax,
    peer,
    snapshot,
)


def run(data):
    spec = data["spec"]
    check(spec["group"] is True, "expected a resident group")
    identity, arrays = fixture(data)
    shape = next(name for name, dims in SHAPES.items() if dims == spec["shape"])
    peer.configure_jax(jax, cpu_async=False if data.get("backend") == "cpu" else None)
    device = jax.devices()[0]
    check(device.platform == data.get("backend", "gpu"), "wrong JAX backend")
    check(
        not jax.config.jax_enable_x64 and not jax.config.jax_disable_jit,
        "wrong JAX settings",
    )
    program = peer.prepare(spec, arrays, True, device)
    steps = GROUP * INTERVALS + 2
    correction = peer.control.adam_schedule(steps)
    prefix = program.sequence[0]
    state, first = program.advance(program.initial(), prefix)
    x, y, _ = program.packed(GROUP + 1)
    losses, checks = [first], []
    for start in range(1, steps - 1, GROUP):
        block = jax.device_put(correction[start : start + GROUP], device)
        state, values = peer.advance_group(program.scan, state, (x, y, block))
        losses.extend(values.tolist())
        if len(losses) in CHECKS:
            checks.append(snapshot(state, spec, arrays[3:], len(losses)))

    tail = prefix[0], jax.device_put(correction[-1], device)
    state, last = program.advance(state, tail)
    losses.append(last)
    checks.append(snapshot(state, spec, arrays[3:], steps, ordinary=True))
    return {
        "case": f"{spec['objective']}-{shape}",
        "shape": spec["shape"],
        "seed": spec["seed"],
        "rate": spec["rate"],
        "mode": "powi",
        "losses": losses,
        "checks": checks,
        "fixture": identity,
        "jax": jax.__version__,
        "backend": device.platform,
        "precision": jax.config.jax_default_matmul_precision,
    }


if __name__ == "__main__":
    peer.control.emit(run(json.loads(input())))
