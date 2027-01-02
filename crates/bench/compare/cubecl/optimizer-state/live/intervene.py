"""Check one backward gate outside timing with a fixed JAX executable."""

import json
import sys
from pathlib import Path

import live_jax as live
import numpy as np
from control_metrics import ATOL, RTOL
from live_jax import digest, require


def run_experiment(directory, path_file, dest):
    import gate_control as oracle
    import jax

    live.configure_jax(jax)
    layout = live.design("cliff")
    rust_file = directory / "cliff-59.json"
    r = live.read_values(rust_file, layout)
    data = json.loads((directory / "cliff-jax59.json").read_bytes())
    trace = json.loads((directory / "trace62.json").read_bytes())
    require(
        trace["issues"] == []
        and trace["rust_trace_sha256"] == digest(path_file.read_bytes()),
        "invalid trajectory",
    )
    require(
        trace["jax_sha256"] == digest((directory / "cliff-jax59.json").read_bytes()),
        "wrong peer",
    )
    require(data["rust_sha256"] == digest(rust_file.read_bytes()), "wrong Rust")
    require(
        jax.devices()[0].device_kind == data["gpu"] and jax.__version__ == data["jax"],
        "version mismatch",
    )
    case = live.values_record(r, layout)
    require(live.canonical(case) == data["input_sha256"], "input mismatch")
    (weights, groups, _, _), _ = oracle.prepare(
        case | {"jax_compact": False, "jax_powi": False}
    )
    controls = live.schedule(oracle, layout, live.rates(layout, r))
    require(digest(controls.tobytes()) == data["controls_sha256"], "controls")
    initialize, step = oracle.updates(
        live.request(layout), checked=True, powi=True, controls=True
    )

    @jax.jit
    def chunk(state, rows, control, gate):
        def tick(state, args):
            batch, c, mask = args
            new, value = step(state, (batch, c), gate=mask)
            return new, (new[0], value)

        return jax.lax.scan(tick, state, (rows, control, gate), unroll=data["unroll"])

    prefix, tail = (jax.tree.map(lambda a, size=n: a[:size], groups[0]) for n in (2, 1))
    n, batch, hidden = (layout[k] for k in ("next_step", "batch", "hidden"))
    rust = np.fromfile(path_file, dtype="<f4").reshape(n + 1, -1)
    features = np.asarray(r["features"], dtype=np.float32).astype(np.float64)
    states = len(features)
    samples = np.asarray(r["samples"])[:, 0].astype(int)
    draws = np.concatenate(
        [samples[: 2 * batch], np.tile(samples, 36), samples[:batch]]
    ).reshape(n, batch)
    gate = trace["first_relu"]
    at, state_id, col = gate["step"] - 1, gate["state"], gate["unit"]
    require(0 < at < n, "no gate")

    def train(mask):
        state = initialize(weights)
        history = [np.asarray(case["weights"], dtype=np.float32).reshape(1, -1)]
        costs = []
        offset = 0
        for rows in (prefix, *(groups * 36), tail):
            last = offset + rows[0].shape[0]
            # Check every row ID against the actual input order of this update.
            require(
                np.array_equal(rows[0], features[draws[offset:last]]),
                "incorrect row order",
            )
            state, (path, loss) = chunk(
                state,
                rows,
                jax.device_put(controls[offset:last].copy()),
                jax.device_put(mask[offset:last]),
            )
            online, values = jax.device_get((path, loss))
            costs.append(values)
            history.append(
                np.concatenate([w.reshape(last - offset, -1) for w in online], axis=1)
            )
            offset = last
        return np.vstack(history), np.concatenate(costs)

    empty = np.zeros((n, batch, hidden), np.int8)
    base, unmodified = train(empty)
    require(
        digest(base.tobytes()) == trace["jax_trace_sha256"],
        "instrumentation changed weights",
    )
    require(
        np.array_equal(unmodified, data["losses"]), "instrumentation changed losses"
    )

    # Project both unmodified histories using f64, as in the original diagnostic.
    def gates(path):
        cut = states * hidden
        z = path[:-1, :cut].reshape(n, states, hidden).astype(np.float64)
        return (features @ z + path[:-1, None, cut : cut + hidden]) > 0

    ar, aj = gates(rust), gates(base)
    where = (np.arange(n)[:, None], draws)
    observed = ar[where]
    conflict = observed != aj[where]
    first = np.zeros_like(conflict)
    first[at, draws[at] == state_id, col] = True
    require(
        first.any() and np.all(conflict[first]) and not conflict[:at].any(),
        "wrong gate",
    )
    target = np.where(observed, 1, -1).astype(np.int8)
    losses = np.asarray(r["losses"])[:, 1]
    results = {}
    report = {
        "step": at + 1,
        "state": state_id,
        "unit": col,
        "rows": np.flatnonzero(first[at, :, col]).tolist(),
        "affected": int(conflict.sum()),
        "counts": int(np.any(conflict, axis=(1, 2)).sum()),
        "results": results,
    }
    for name, mask in [
        ("untouched", empty),
        ("placebo", np.where(first, -target, 0)),
        ("first", np.where(first, target, 0)),
        ("all_discrepancies", np.where(conflict, target, 0)),
        ("all_rust", target),
    ]:
        trial, cost = (
            (base, unmodified) if name == "untouched" else train(mask.astype(np.int8))
        )
        require(np.array_equal(trial[: at + 1], base[: at + 1]), "early weight change")
        require(
            np.array_equal(cost[: at + 1], unmodified[: at + 1]), "forward pass changed"
        )
        if name == "placebo":
            require(
                np.array_equal(trial, base) and np.array_equal(cost, unmodified),
                "placebo changed trajectory",
            )
        gap = np.max(np.abs(rust - trial), axis=1)
        diff = np.abs(cost - losses)
        bad = np.flatnonzero(diff > ATOL + RTOL * np.abs(cost.astype(np.float64)))
        delta = np.flatnonzero(np.any(base != trial, axis=1))
        results[name] = {
            "changed": int(delta[0]) if len(delta) else None,
            "immediate": float(gap[at + 1]),
            "peak": float(gap.max()),
            "final": float(gap[-1]),
            "peak_loss": float(diff.max()),
            "first_bad": int(bad[0] + 1) if len(bad) else None,
            "violations": len(bad),
            "path_sha256": digest(trial.tobytes()),
        }
        print(name, results[name], flush=True)
    with dest.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run_experiment(*map(Path, sys.argv[1:]))
