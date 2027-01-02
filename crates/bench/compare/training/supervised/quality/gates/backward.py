"""Audit actual CPU plan activations and a JAX backward probe outside timing."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from probe import (
    HERE,
    SHAPES,
    call,
    check,
    configure_jax,
    intervene,
    panel,
    peer,
    process,
    replay,
    review,
    same_run,
)


def monitored(sink):
    """The same boolean tensor feeds the diagnostic and the cotangent selection."""

    @jax.custom_vjp
    def relu(z, clock):
        return jax.nn.relu(z)

    def forward(z, clock):
        return jax.nn.relu(z), (clock, z > 0)

    def backward(saved, derivative):
        clock, gate = saved
        jax.debug.callback(sink, clock, gate, ordered=True)
        return jnp.where(gate, derivative, 0.0), None

    relu.defvjp(forward, backward)

    def network(params, x, clock):
        w, b, v, offset = params
        return relu(x @ w + b, clock) @ v + offset

    return network


def audit(ordinary, build, shape):
    """Compare every synchronized state and scalar as bits before using the gates."""
    n, _, h, _ = shape
    states = []
    masks = []

    def capture(clock, gate):
        data = np.asarray(gate)
        masks.append((int(clock), data.copy()))

    def snapshot(state, value):
        leaves = [np.asarray(t) for t in jax.tree.leaves(state)]
        check(int(leaves[-1]) == len(states) + 1, "nonsequential clock")
        check(all(a.dtype == np.float32 for a in leaves[:-1]), "expected f32 state")
        states.append(
            b"".join(a.tobytes() for a in leaves) + np.float32(value).tobytes()
        )

    original = ordinary(129, 1, True, observe=snapshot)
    expected = states
    states = []
    observed = build(monitored(capture))(129, 1, True, observe=snapshot)
    jax.effects_barrier()
    check(len(expected) == len(states) == len(masks) == 129, "incomplete trace")
    for step, (a, b, (clock, mask)) in enumerate(
        zip(expected, states, masks, strict=True)
    ):
        check(a == b, f"observer changed optimizer or losses at update {step + 1}")
        check(
            clock == step and mask.shape == (n, h) and mask.dtype == bool,
            "invalid JAX trace",
        )
    check(same_run(original, observed), "observer changed JAX output")
    return [m for _, m in masks], review.sha(b"".join(states))


class Prefixes:
    """Request n+1 to read the actual mask for the update starting at n."""

    def __init__(self, worker, masks):
        self.call = lambda n: call(worker, [n, 1, True])
        self.full = self.call(129)
        self.row = self.call(0)
        self.masks = masks
        self.rust = hashlib.sha256()
        self.jax = hashlib.sha256()
        self.changes = []

    def __call__(self, n):
        row = self.row
        if n == 129:
            check(same_run(row, self.full), "uninterrupted fit changed")
            return row, None, None
        self.row = self.call(n + 1)
        check(
            self.row["traces"][0] == self.full["traces"][0][: n + 1],
            "Rust prefix changed",
        )
        words = self.row["backward_switches"]
        mask = self.masks[n]
        raw = np.asarray(words, dtype="<u8").view(np.uint8)
        bits = np.unpackbits(raw, bitorder="little")
        check(
            len(words) == (mask.size + 63) // 64 and not bits[mask.size :].any(),
            "bad Rust trace",
        )
        rust = bits[: mask.size].reshape(mask.shape)
        self.rust.update(raw)
        self.jax.update(np.packbits(mask, bitorder="little"))
        changed = int(np.count_nonzero(rust != mask))
        if changed:
            self.changes.append([n + 1, changed])
        return row, words, mask


def measure(binary, source, device):
    objective, width, *power = source["case"].split("-")
    spec = {
        "shape": SHAPES[width],
        "objective": objective,
        "seed": source["seed"],
        "rate": 0.004,
    }
    key = {k: source[k] for k in ("case", "seed", "fixture")}
    with process([binary, "--cpu-plan", "--switches"]) as worker:
        data = call(worker, spec)
        fingerprint, arrays = panel.rust_header(data, spec, "cpu", cpu_plan=True)
        check(fingerprint == source["fixture"], "different input")

        def build(network=None):
            return peer.build(
                spec, arrays, bool(power), device, diagnostic_network=network
            )

        ordinary = build()
        try:
            masks, state = audit(ordinary, build, spec["shape"])
        except ValueError as exc:
            return {**key, "invalid_observer": str(exc)}
        feed = Prefixes(worker, masks)
        result, checkpoints = replay(
            worker, ordinary, arrays, spec, source, recorded=feed
        )
        result["state_sha256"] = state
        result["masks_sha256"] = [feed.rust.hexdigest(), feed.jax.hexdigest()]
        result["changes"] = feed.changes
    if "gate" in result:
        intervene(result, checkpoints, spec, arrays, build)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("--case", choices=[k for k in review.CASES if "-wide" in k])
    cli.add_argument("--seed", type=int, choices=review.SEEDS)
    args = cli.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", RAYON_NUM_THREADS="1")
    configure_jax(jax, cpu_async=False)
    check(not jax.config.jax_enable_x64, "expected f32 JAX")
    (device,) = jax.devices()
    panel_data = review.verify((HERE.parent / "plan" / "seeds.jsonl").read_bytes())
    for case, sources in panel_data.items():
        if "-wide" not in case or args.case and case != args.case:
            continue
        for source in sources:
            if args.seed is None or args.seed == source["seed"]:
                record = measure(args.program, source, device)
                print(
                    json.dumps(record, allow_nan=False, separators=(",", ":")),
                    flush=True,
                )
                jax.clear_caches()


if __name__ == "__main__":
    main()
