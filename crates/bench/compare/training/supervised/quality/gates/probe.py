"""Replay saved checkpoints and perturb exactly one ReLU derivative, outside timing."""

import argparse
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

import jax_peer as peer
import panel
import review
from _fixture import SHAPES, check
from control_config import call, configure_jax, process


def flipped_network(step, row, unit):
    """Leave the primal alone. Reverse the derivative switch at one coordinate."""

    @jax.custom_jvp
    def relu(z, clock):
        return jax.nn.relu(z)

    @relu.defjvp
    def derivative(primals, tangents):
        z, clock = primals
        active = z > 0
        change = clock == step - 1  # the input state's Adam clock
        gate = active.at[row, unit].set(active[row, unit] ^ change)
        return relu(z, clock), jnp.where(gate, tangents[0], 0.0)

    def network(params, x, clock):
        w, b, v, offset = params
        return relu(x @ w + b, clock) @ v + offset

    return network


@jax.jit
def active(weight, bias, rows):
    return rows @ weight + bias > 0


def gate_pair(spec, x, params, steps, switches=None, observed=None):
    """Use f64 dots on both f32 snapshots to remove dot order as a variable."""
    n, d, h, c = spec["shape"]
    rows = x.reshape(16, n, d)[steps % 16].astype(np.float64)

    def preactivation(weights):
        w, b, _, _ = peer.control.unpack(weights.astype(np.float64), d, h, c)
        return rows @ w + b

    a, b = map(preactivation, params)
    if switches is None:
        changed = (a > 0) != (b > 0)
    else:
        check(len(switches) == (n * h + 63) // 64, "bad switch count")
        packed = np.asarray(switches, dtype="<u8").view(np.uint8)
        bits = np.unpackbits(packed, bitorder="little")
        check(not bits[n * h :].any(), "bad switch padding")
        rust = bits[: n * h].reshape(n, h).astype(bool)
        if observed is None:
            w, bias, _, _ = peer.control.unpack(params[1], d, h, c)
            jax_mask = np.asarray(active(w, bias, rows.astype(np.float32)))
        else:
            check(observed.shape == (n, h) and observed.dtype == bool, "bad JAX mask")
            jax_mask = observed
        changed = rust != jax_mask
    if not changed.any():
        return None
    i, j = map(int, np.argwhere(changed)[0])
    return {
        "step": steps + 1,
        "row": i,
        "unit": j,
        "count": int(changed.sum()),
        "rust_z": float(a[i, j]),
        "jax_z": float(b[i, j]),
        **(
            {"rust_active": bool(rust[i, j]), "jax_active": bool(jax_mask[i, j])}
            if switches is not None
            else {}
        ),
    }


def same_run(a, b):
    return all(
        np.array_equal(np.asarray(a[k], np.float32), np.asarray(b[k], np.float32))
        for k in ("params", "scores", "traces")
    )


def replay(worker, regular, arrays, spec, source, native=False, *, recorded=None):
    """Regenerate every prefix. Verify all archived observables before intervention."""
    initial = panel.initial_loss(spec, arrays)
    result = {
        "case": source["case"],
        "seed": source["seed"],
        "fixture": source["fixture"],
    }
    observed = {}
    checkpoints = {}
    gate = None
    for n in range(130):
        if recorded is None:
            r = call(worker, [n, 1, True])
            switches = r["switches"] if native and n < 129 else None
            observed_mask = None
        else:
            r, switches, observed_mask = recorded(n)
        j = regular(n, 1, True)
        params = [np.asarray(t["params"], np.float32) for t in (r, j)]
        gap = np.abs(params[0].astype(np.float64) - params[1])
        worst = int(gap.argmax())
        if (
            "first_param" not in result
            and not np.isclose(*params, atol=panel.ATOL, rtol=panel.RTOL).all()
        ):
            result["first_param"] = n
        if gate is not None and n == gate["step"]:
            gate.update(after=float(gap.max()), argmax=worst)
            checkpoints[n] = (r, j)
        if gate is None and n < 129:
            gate = gate_pair(spec, arrays[1], params, n, switches, observed_mask)
            if gate is not None:
                gate["before"] = float(gap.max())
                result["gate"] = gate
                checkpoints[n] = (r, j)
        key = str(n)
        if key in review.POINTS:
            records = {"rust": r, "jax": j}
            full = panel.verify(
                records, arrays[0], arrays[-1], spec["objective"], n, 1, initial
            )
            check(full["gap"] == source["gap"][key], f"gap at {n} changed")
            observed[key] = full
        if n == 129:
            checkpoints[n] = (r, j)

    for side in review.SIDES:
        digest = review.sha(review.line([observed[k][side] for k in review.POINTS]))
        check(digest == source["worker_sha256"][side], f"{side} trajectory changed")
    return result, checkpoints


def intervene(result, checkpoints, spec, arrays, build):
    gate = result["gate"]
    n, i, j = gate["step"], gate["row"], gate["unit"]
    placebo = build(flipped_network(0, i, j))
    changed = build(flipped_network(n, i, j))
    for steps, (rust, original) in checkpoints.items():
        check(same_run(placebo(steps, 1, True), original), "no-op changed JAX")
        other = changed(steps, 1, True)
        if steps < n:
            check(same_run(original, other), "earlier update changed")
            continue
        check(
            original["traces"][0][:n] == other["traces"][0][:n], "forward loss changed"
        )
        if steps == n:
            delta = np.abs(
                np.asarray(rust["params"], np.float32).astype(np.float64)
                - np.asarray(other["params"], np.float32)
            )
            gate["intervention"] = float(delta.max())
        if steps == 129:
            trial = panel.verify(
                {"rust": rust, "jax": other},
                arrays[0],
                arrays[-1],
                spec["objective"],
                steps,
                1,
                panel.initial_loss(spec, arrays),
            )
            result["perturbed"] = {
                "close": trial["close"],
                "gap": trial["gap"],
                "quality": trial["jax"]["quality"],
                "disagreements": trial.get("disagreements"),
            }


def diagnose(binary, source, device, native=False):
    objective, width, *audit = source["case"].split("-")
    spec = {
        "shape": SHAPES[width],
        "seed": source["seed"],
        "objective": objective,
        "rate": 0.004,
    }
    with process([binary, "--switches"] if native else [binary]) as worker:
        data = call(worker, spec)
        fingerprint, arrays = panel.rust_header(data, spec, "cpu")
        check(fingerprint == source["fixture"], "fixture identity changed")

        def build(network=None):
            return peer.build(
                spec, arrays, bool(audit), device, diagnostic_network=network
            )

        result, controls = replay(worker, build(), arrays, spec, source, native)
    if "gate" in result:
        intervene(result, controls, spec, arrays, build)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("--case", choices=review.CASES)
    cli.add_argument("--seed", type=int, choices=review.SEEDS)
    cli.add_argument(
        "--switches",
        action="store_true",
        help="compare a Burn identity readout and a JIT f32 JAX projection",
    )
    args = cli.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", RAYON_NUM_THREADS="1")
    configure_jax(jax, cpu_async=False)
    check(not jax.config.jax_enable_x64, "expected f32 JAX")
    (device,) = jax.devices()
    payload = (HERE.parent / "seeds.jsonl").read_bytes()
    review.verify(payload)
    for row in map(json.loads, payload.splitlines()[1:]):
        case = row["case"]
        if (args.case and args.case != case) or (not args.case and "-wide" not in case):
            continue
        if args.seed is not None and args.seed != row["seed"]:
            continue
        record = diagnose(args.program, row, device, args.switches)
        print(review.line(record).decode().rstrip(), flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
