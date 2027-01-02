"""Locate the first differing ReLU gate estimate outside the timed replay."""

import argparse
import json
import os
from pathlib import Path

import live_jax as live
import numpy as np
from control_drift import divergence, loss_difference
from live_jax import digest, require


def trajectory(data, rust, case):
    import control_jax as oracle
    import jax

    live.configure_jax(jax)
    gpu = jax.devices()[0]
    require(
        gpu.platform == "gpu"
        and gpu.device_kind == data["gpu"]
        and jax.__version__ == data["jax"],
        "JAX or device mismatch",
    )
    record = live.values_record(rust, case)
    require(live.canonical(record) == data["input_sha256"], "wrong workload")
    (weights, groups, _, _), _ = oracle.prepare(
        record | {"jax_compact": False, "jax_powi": False}
    )
    controls = live.schedule(oracle, case, live.rates(case, rust))
    require(digest(controls.tobytes()) == data["controls_sha256"], "wrong controls")
    initialize, step = oracle.updates(
        live.request(case), checked=True, powi=True, controls=True
    )

    def collect(state, batch):
        new, value = step(state, batch)
        return new, (new[0], value)

    @jax.jit
    def run(state, rows, control):
        return jax.lax.scan(
            collect,
            state,
            (rows, control),
            unroll=min(data["unroll"], control.shape[0]),
        )

    prefix, tail = (jax.tree.map(lambda a, size=n: a[:size], groups[0]) for n in (2, 1))
    state = initialize(weights)
    history = [np.asarray(record["weights"], dtype=np.float32).reshape(1, -1)]
    losses = []
    pos = 0
    n = case["next_step"]
    keys = {2: "prefix_target", n - 1: "target", n: "next_target"}
    issues = []
    for rows in (prefix, *(groups * 36), tail):
        size = rows[0].shape[0]
        c = jax.device_put(controls[pos : pos + size].copy())
        state, (path, loss) = run(state, rows, c)
        pos += size
        host, cost = jax.device_get((path, loss))
        history.append(np.concatenate([a.reshape(size, -1) for a in host], axis=1))
        losses.append(cost)
        if pos in keys:
            online, target = live.snapshot(jax, state, pos)
            if not np.array_equal(target, data[keys[pos]]):
                issues.append({"target": pos})
            if not np.array_equal(online, history[-1][-1]):
                issues.append({"online_output": pos})
    require(pos == n, "trajectory incomplete")
    return np.vstack(history), np.concatenate(losses), issues


def validate(path, values, case):
    n = case["next_step"]
    require(
        path.shape == (n + 1, len(values["initial"])) and np.isfinite(path).all(),
        "invalid parameter path",
    )
    mismatches = []
    for k, t in (
        ("initial", 0),
        ("prefix_online", 2),
        ("online", n - 1),
        ("next_online", n),
    ):
        if not np.array_equal(path[t], values[k]):
            mismatches.append(k)
        if t:
            key = k.replace("online", "target")
            if not np.array_equal(path[t - t % case["sync"]], values[key]):
                mismatches.append(key)
    return mismatches


def summarize(record, case, paths, losses):
    sample = record["problem"]["samples"]
    batch = case["batch"]
    samples = sample[: 2 * batch] + sample * 36 + sample[:batch]
    problem = record["problem"] | {
        "samples": samples,
        "spec": live.request(case) | {"steps": case["next_step"]},
    }
    # Match the original f64 reconstruction on the sampled states.
    out = divergence(problem, paths, losses)
    gaps = np.abs(paths[0] - paths[1])
    peak = gaps.max(axis=1)
    loss = np.abs(losses[0] - losses[1])
    gate = out["first_relu"]
    points = {2, len(peak) - 1, int(np.argmax(loss)) + 1, int(np.argmax(peak))}
    for threshold in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        at = np.flatnonzero(peak > threshold)
        if len(at):
            points.add(int(at[0]))
    first = loss_difference(*losses)["first_loss_outside_tolerance"]
    for item in (first, gate):
        if item:
            t = item["step"]
            points.update([t - 1, t, t + 1, t - t % case["sync"]])
    out["checkpoints"] = [
        {
            "step": i,
            "max_abs": float(peak[i]),
            "parameter": int(np.argmax(gaps[i])),
            "loss_gap": float(loss[i - 1]),
            "synced": i % case["sync"] == 0,
        }
        for i in sorted(points)
        if 0 < i < len(peak)
    ]
    out["first_loss_outside_tolerance"] = first
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("rust", "jax", "binary", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    require(not args.output.exists(), "choose a fresh report")
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    case = live.design("cliff")
    rust = live.read_values(args.rust, case)
    peer = json.loads(args.jax.read_bytes())
    mode = peer.get("xla_mode")
    script = Path(live.__file__)
    if mode is not None:
        require(mode in ("default", "deterministic"), "unknown XLA settings")
        require(peer["other_xla_flags_sha256"] == digest(b""), "unexpected XLA flags")
        script = script.with_name("solo_jax.py")
    if mode == "default":
        os.environ.pop("XLA_FLAGS", None)
    else:
        os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"
    require(
        peer["case"] == case and peer["rust_sha256"] == digest(args.rust.read_bytes()),
        "wrong reference",
    )
    require(
        peer["script_sha256"] == digest(script.read_bytes())
        and peer["source_sha256"]
        == digest((live.DRIVER / "control_jax.py").read_bytes()),
        "wrong worker source",
    )
    require(live.compare(rust, peer) == peer["checks"], "changed comparison")
    binary = np.fromfile(args.binary, dtype="<f4").reshape(case["next_step"] + 1, -1)
    refs = {key: rust[key][0] for key in live.KEYS} | {"initial": rust["initial"]}
    require(not validate(binary, refs, case), "Rust endpoint mismatch")
    matrix = np.asarray(rust["losses"], dtype=np.float32)
    require(np.array_equal(matrix[:, 0], matrix[:, 1]), "Rust losses disagree")
    path, measured, issues = trajectory(peer, rust, case)
    issues.extend(validate(path, peer | {"initial": rust["initial"]}, case))
    original = np.asarray(peer["losses"], dtype=np.float32)
    mismatch = np.flatnonzero(measured != original)
    if len(mismatch):
        issues.append({"loss_step": int(mismatch[0]) + 1, "count": len(mismatch)})
    report = {
        "jax_sha256": digest(args.jax.read_bytes()),
        "rust_trace_sha256": digest(args.binary.read_bytes()),
        "jax_trace_sha256": digest(path.tobytes()),
        "unroll": peer["unroll"],
        "issues": issues,
    }
    if not issues:
        report.update(
            summarize(
                live.values_record(rust, case),
                case,
                (binary, path),
                (matrix[:, 0], original),
            )
        )
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(
        "issues",
        issues,
        "first_relu",
        report.get("first_relu"),
        "changed_steps",
        report.get("steps_with_relu_difference"),
    )
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
