"""Checked JAX updates on resident batches, with step or group completion."""

import json
import math
import sys
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from _fixture import check, class_width, fixture, group_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import control_jax as control
from control_config import configure_jax
from control_profiling import profiler, self_memory


class Program(NamedTuple):
    """Resident inputs and update functions. The caller owns the live Adam state."""

    initial: Callable
    sequence: tuple
    packed: Callable
    advance: Callable
    scan: Callable


def prepare(spec, arrays, powi, device, *, diagnostic_network=None):
    batch, width, hidden, outputs = spec["shape"]
    classes = class_width(spec["objective"], outputs)
    group = spec.get("group", False)
    host, x, y, _, _ = arrays
    weights = control.unpack(host, width, hidden, outputs)
    if classes:
        counts = y[:, :classes]
        mass = counts.sum(axis=1, keepdims=True, dtype=np.float64)
        y = y.copy()
        y[:, :classes] = counts / mass
    x, y = x.reshape(16, batch, width), y.reshape(16, batch, outputs)
    schedule = control.adam_schedule(129) if powi else None

    def upload(tree):
        resident = jax.block_until_ready(jax.device_put(tree, device))
        check(
            all(
                t.device == device and t.dtype == jnp.float32
                for t in jax.tree.leaves(resident)
            ),
            "expected resident f32 arrays",
        )
        return resident

    @lru_cache(maxsize=1)
    def packed(steps):
        return upload(group_rows(x, y, schedule, steps))

    # Keep a separate prefix when the remaining updates use a scan.
    length = 1 if group else 129
    batches = tuple(zip(x[:length], y[:length], strict=True))
    corrections = tuple(schedule[:length]) if powi else ()
    weights, batches, corrections = upload((weights, batches, corrections))
    sequence = tuple(
        (batches[i % len(batches)], corrections[i] if powi else None)
        for i in range(length)
    )
    adam = control.adam(spec["rate"], checked=True, powi=powi)

    def loss(params, x, target, clock):
        # The optional, untimed probe can perturb one derivative at one step.
        # The worker protocol always traces the unmodified network.
        z = (
            control.network(params, x)
            if diagnostic_network is None
            else diagnostic_network(params, x, clock)
        )
        if not classes:
            return jnp.mean(jnp.square(z - target))
        logits, probs = z[:, :classes], target[:, :classes]
        lp = jax.nn.log_softmax(logits, axis=1)
        # An unlabelled class stays in the denominator even at an overflowing gap.
        rows = -(probs * jnp.where(probs == 0, 0.0, lp)).sum(axis=1)
        ce = jnp.where(jnp.isfinite(logits).all(), rows.mean(), jnp.nan)
        if classes == outputs:
            return ce
        return ce + jnp.mean(jnp.square(z[:, classes:] - target[:, classes:]))

    def step(state, batch, schedule):
        value, grad = jax.value_and_grad(loss)(state[0], *batch, state[-1])
        return adam(state, value, grad, schedule)

    single = jax.jit(step)

    @jax.jit
    def scan(state, rows):
        def body(state, row):
            return step(state, row[:2], row[2] if powi else None)

        return jax.lax.scan(body, state, rows)

    @jax.jit
    def start(weights):
        zero = jax.tree.map(jnp.zeros_like, weights)
        return weights, zero, zero, jnp.int32(0)

    def advance(state, inputs):
        candidate, scalar = single(state, *inputs)
        value = float(np.asarray(scalar))
        jax.block_until_ready(candidate)
        if not math.isfinite(value):
            raise ValueError("nonfinite step")
        return candidate, value

    return Program(partial(start, weights), sequence, packed, advance, scan)


def advance_group(scan, state, inputs):
    candidate, losses = scan(state, inputs)
    losses = np.asarray(losses)
    jax.block_until_ready(candidate)
    check(np.isfinite(losses).all(), "nonfinite group")
    return candidate, losses


def build(spec, arrays, powi, device, *, diagnostic_network=None):
    initial, sequence, packed, advance, scan = prepare(
        spec, arrays, powi, device, diagnostic_network=diagnostic_network
    )
    group = spec.get("group", False)
    evaluation = arrays[3]

    def run(steps, count, inspect, profile=False, *, observe=None):
        # Optional host inspection after an ordinary synchronization. It never
        # enters the jitted optimizer or the measured worker protocol.
        if observe is not None:
            check(
                not profile and not group and count == 1, "expected one diagnostic fit"
            )
        check(0 <= steps <= 129 and 1 <= count <= 128, "bad request")
        check(
            type(profile) is bool and (not profile or (steps > 1 and count == 1)),
            "expected a single fit for profiling",
        )
        times, traces = [], []
        block = packed(steps) if group and steps > 1 else None
        for _ in range(count):
            state = initial()
            values = []
            if steps:
                state, loss0 = advance(state, sequence[0])
                values.append(loss0)
                if observe is not None:
                    observe(state, loss0)
            else:
                jax.block_until_ready(state)
            rest = sequence[1:steps]
            stop = profiler()[0] if profile else None
            try:
                begin = perf_counter_ns()
                if block is None:
                    for inputs in rest:
                        state, scalar = advance(state, inputs)
                        values.append(scalar)
                        if observe is not None:
                            observe(state, scalar)
                else:
                    state, losses = advance_group(scan, state, block)
                if steps > 1:
                    times.append(perf_counter_ns() - begin)
            finally:
                if stop is not None:
                    stop()
            if block is not None:
                # JSON conversion follows the completed host read.
                values.extend(losses.tolist())
            traces.append(values)
        record = {"times_ns": times, "traces": traces}
        if inspect:
            check(int(np.asarray(state[-1])) == steps, "Adam clock drift")
            host = jax.device_get(state[0])
            record["params"] = np.concatenate([p.reshape(-1) for p in host]).tolist()
            record["scores"] = np.asarray(control.infer(state[0], evaluation)).tolist()
        return record

    return run


def main():
    req = json.loads(input())
    data, powi = req["data"], req["powi"]
    configure_jax(jax, cpu_async=req["cpu_async"])
    check(not jax.config.jax_enable_x64, "expected f32 JAX")
    fingerprint, arrays = fixture(data)
    begin = perf_counter_ns()
    device = jax.devices()[0]
    check(
        device.platform == data["backend"] == jax.default_backend(), "wrong JAX device"
    )
    run = build(data["spec"], arrays, powi, device)
    control.emit(
        {
            "setup_ns": perf_counter_ns() - begin,
            "jax": jax.__version__,
            "backend": device.platform,
            "device": device.device_kind,
            "precision": jax.config.jax_default_matmul_precision,
            "boundary": "group" if data["spec"].get("group") else "step",
            "powi": powi,
            "cpu_async": jax.config.values.get("jax_cpu_enable_async_dispatch"),
            "host_memory": sys.platform.startswith("linux"),
            "fixture": fingerprint,
            "checked_gradients": True,
            "x64": jax.config.jax_enable_x64,
            "jit": not jax.config.jax_disable_jit,
        }
    )
    del data, arrays, req
    for line in sys.stdin:
        message = json.loads(line)
        control.emit(self_memory() if message == "host_memory" else run(*message))


if __name__ == "__main__":
    main()
