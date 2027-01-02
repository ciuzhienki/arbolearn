"""Replay saved derivatives on new optimizer trajectories outside all timers."""

import argparse
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from backward import Prefixes, audit
from probe import (
    HERE,
    SHAPES,
    call,
    check,
    configure_jax,
    panel,
    peer,
    process,
    review,
    same_run,
)


def prescribed(masks, observe):
    """Use only the supplied derivative. Observe the unmodified branch decision."""
    choices = jnp.asarray(masks)

    @jax.custom_vjp
    def relu(z, clock):
        return jax.nn.relu(z)

    def forward(z, clock):
        return relu(z, clock), (clock, z > 0)

    def backward(saved, derivative):
        clock, original = saved
        chosen = choices[clock]
        jax.debug.callback(observe, clock, original, chosen, ordered=True)
        return jnp.where(chosen, derivative, 0.0), None

    relu.defvjp(forward, backward)

    def network(params, x, clock):
        w, b, v, offset = params
        return relu(x @ w + b, clock) @ v + offset

    return network


def fixed(build, masks):
    events = []
    states = []

    def observe(clock, actual, chosen):
        events.append(
            (int(clock), np.asarray(actual).copy(), np.asarray(chosen).copy())
        )

    def snapshot(state, loss):
        leaves = [np.asarray(t) for t in jax.tree.leaves(state)]
        check(int(leaves[-1]) == len(states) + 1, "clock drift")
        states.append(
            b"".join(a.tobytes() for a in leaves) + np.float32(loss).tobytes()
        )

    run = build(prescribed(masks, observe))
    final = run(129, 1, True, observe=snapshot)
    jax.effects_barrier()
    check(len(states) == len(events) == len(masks) == 129, "incomplete replay")
    edits = []
    for i, (clock, actual, chosen) in enumerate(events):
        check(clock == i and np.array_equal(chosen, masks[i]), "wrong derivative")
        check(
            actual.shape == chosen.shape and actual.dtype == chosen.dtype == bool,
            "wrong mask",
        )
        if count := int(np.count_nonzero(actual != chosen)):
            row, unit = map(int, np.argwhere(actual != chosen)[0])
            edits.append([i + 1, count, row, unit])
    return run, final, states, edits


def split_score(index, spec, features, rust, jax_record):
    """Symmetric product difference in f64, plus the observed readout residual."""
    _, d, h, c = spec["shape"]
    row, column = divmod(index, c)
    x = features[row].astype(np.float64)

    def parts(record):
        params = np.asarray(record["params"], np.float32).astype(np.float64)
        w, b, v, offset = peer.control.unpack(params, d, h, c)
        a = np.maximum(x @ w + b, 0)
        weight = v[:, column]
        bias = offset[column]
        y = a @ weight + bias
        score = np.asarray(record["scores"], np.float32).reshape(-1)[index]
        return a, weight, bias, y, float(score)

    a, w, b, y, p = parts(rust)
    u, v, t, z, q = parts(jax_record)
    terms = {
        "representation": float((a - u) @ ((w + v) / 2)),
        "output_weight": float(((a + u) / 2) @ (w - v)),
        "output_bias": float(b - t),
        "inference": float((p - y) - (q - z)),
    }
    check(abs(sum(terms.values()) - (p - q)) < 1e-12, "decomposition failed")
    tolerance = panel.ATOL + panel.RTOL * abs(float(z))
    return {
        "index": index,
        "observed": p - q,
        "f64": float(y - z),
        "tolerance": tolerance,
        **terms,
    }


def masks_from(worker, observed, saved):
    feed = Prefixes(worker, observed)
    rust = np.empty_like(observed)
    checkpoints = {}
    for i in range(130):
        row, words, _ = feed(i)
        if str(i) in review.POINTS:
            checkpoints[i] = row
        if words is not None:
            bits = np.asarray(words, dtype="<u8").view(np.uint8)
            rust[i] = np.unpackbits(
                bits, bitorder="little", count=rust[i].size
            ).reshape(rust[i].shape)
    check(
        [feed.rust.hexdigest(), feed.jax.hexdigest()] == saved["masks_sha256"],
        "masks changed",
    )
    check(saved["changes"] == feed.changes, "differences changed")
    return rust, checkpoints


def diagnose(binary, device, source, saved):
    objective, width, *power = source["case"].split("-")
    spec = {
        "shape": SHAPES[width],
        "objective": objective,
        "seed": source["seed"],
        "rate": 0.004,
    }
    with process([binary, "--cpu-plan", "--switches"]) as worker:
        header = call(worker, spec)
        token, arrays = panel.rust_header(header, spec, "cpu", cpu_plan=True)
        check(token == source["fixture"] == saved["fixture"], "input mismatch")

        def build(network=None):
            return peer.build(
                spec, arrays, bool(power), device, diagnostic_network=network
            )

        ordinary = build()
        observed, digest = audit(ordinary, build, spec["shape"])
        check(digest == saved["state_sha256"], "different original optimizer")
        rust, checkpoints = masks_from(worker, observed, saved)

    initial = panel.initial_loss(spec, arrays)

    def compare(n, other):
        return panel.verify(
            {"rust": checkpoints[n], "jax": other},
            arrays[0],
            arrays[-1],
            objective,
            n,
            1,
            initial,
        )

    def digest_states(states):
        return review.sha(b"".join(states))

    _, control, baseline, wrong = fixed(build, observed)
    check(not wrong and digest_states(baseline) == digest, "self replay changed state")
    originals = {n: ordinary(n, 1, True) for n in checkpoints}
    check(same_run(originals[129], control), "self replay changed outputs")
    reports = [compare(n, o) for n, o in originals.items()]
    for side in review.SIDES:
        expected = review.sha(review.line([r[side] for r in reports]))
        check(source["worker_sha256"][side] == expected, "different original outputs")

    run, final, states, edits = fixed(build, rust)
    first = edits[0][0] if edits else 130
    check(bool(edits) == bool(saved["changes"]), "unexpected intervention")
    if edits:
        g = saved["gate"]
        check(
            edits[0] == [g["step"], g["count"], g["row"], g["unit"]],
            "first change moved",
        )
    check(states[: first - 1] == baseline[: first - 1], "earlier state changed")
    check(
        final["traces"][0][:first] == control["traces"][0][:first],
        "loss before substitution changed",
    )
    checks = {}
    for n in checkpoints:
        other = final if n == 129 else run(n, 1, True)
        jax.effects_barrier()
        check(other["traces"][0] == final["traces"][0][:n], "loss prefix changed")
        if n < first:
            check(same_run(originals[n], other), "earlier outputs changed")
        trial = compare(n, other)
        checks[n] = trial["close"]
    result = {
        "edits": edits,
        "state_sha256": digest_states(states),
        "close": checks,
        "gap": trial["gap"],
        "quality": trial["jax"]["quality"],
        "disagreements": trial.get("disagreements"),
    }
    if mismatch := trial["gap"]["scores"]["first"]:
        result["decomposition"] = split_score(
            mismatch["index"], spec, arrays[3], checkpoints[129], final
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("--case", choices=[c for c in review.CASES if "-wide" in c])
    cli.add_argument("--seed", type=int, choices=review.SEEDS)
    args = cli.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", RAYON_NUM_THREADS="1")
    configure_jax(jax, cpu_async=False)
    check(not jax.config.jax_enable_x64, "expected f32")
    (device,) = jax.devices()
    prior = (HERE / "backward.jsonl").read_bytes()
    check(
        review.sha(prior)
        == "cd4da6f681bbce5e61a8d2c64cd39058802f4e60a31737813cc468f02ad21fac",
        "backward archive changed",
    )
    saved = {(s["case"], s["seed"]): s for s in map(json.loads, prior.splitlines())}
    panel_data = review.verify((HERE.parent / "plan" / "seeds.jsonl").read_bytes())
    invalid = 0
    for case, sources in panel_data.items():
        if "-wide" not in case or args.case and args.case != case:
            continue
        for source in sources:
            seed = source["seed"]
            if args.seed is not None and args.seed != seed:
                continue
            row = {"case": case, "seed": seed, "fixture": source["fixture"]}
            try:
                row.update(diagnose(args.program, device, source, saved[case, seed]))
            except ValueError as exc:
                row["invalid_observer"] = str(exc)
                invalid += 1
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
            jax.clear_caches()
    return int(invalid > 0)


if __name__ == "__main__":
    raise SystemExit(main())
