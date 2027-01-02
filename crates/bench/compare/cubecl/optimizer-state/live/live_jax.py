"""Compare continued Rust and JAX updates from a single resident control replay."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

ROOT = Path.cwd()
DRIVER = ROOT / "crates/bench/compare/training"
sys.path.insert(0, str(DRIVER))
sys.path.insert(0, str(ROOT / "device/bench"))
from _timing import p95
from control_config import configure_jax, group_controls
from control_metrics import ATOL, RTOL

CASES = {"lake": ("double", 35, 17, 31, 8, 41), "cliff": ("dqn", 8, 128, 127, 7, 9109)}
KEYS = (
    "prefix_online",
    "prefix_target",
    "online",
    "target",
    "next_online",
    "next_target",
)
FIELDS = ("state", "action", "next", "reward", "discount")
DEFAULT_RATE = 0.004


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def design(task):
    method, width, batch, hidden, sync, seed = CASES[task]
    return {
        "task": task,
        "method": method,
        "width": width,
        "batch": batch,
        "hidden": hidden,
        "sync": sync,
        "seed": seed,
        "prefix": 2,
        "warmup_groups": 8,
        "timed_groups": 64,
        "next_step": 2 + 72 * width + 1,
    }


def request(case):
    return {
        k: case[k] for k in ("task", "method", "seed", "batch", "hidden", "sync")
    } | {
        "steps": 2 * case["width"],
        "group_steps": case["width"],
        "engine": "rolling",
        "gamma": 0.95,
        "rate": DEFAULT_RATE,
        "inference": "resident",
        "boundary": "fit",
    }


def read_values(path, case):
    if path is None:
        return None
    raw = path.read_text()
    if raw.lstrip().startswith("{"):
        data = json.loads(raw)
    else:
        matches = [
            json.loads(s.split("MCTS_LIVE_VALUES ", 1)[1])
            for s in raw.splitlines()
            if "MCTS_LIVE_VALUES " in s
        ]
        (data,) = (r for r in matches if r["task"] == case["task"])
    for k, v in case.items():
        require(data[k] == v, f"wrong Rust {k}")
    return data


def values_record(rust, case):
    # The rolling worker has already applied gamma and marked terminal rows.
    legal = rust["legal"]
    samples = [dict(zip(FIELDS, t, strict=True)) for t in rust["samples"]]
    problem = {
        "spec": request(case),
        "features": rust["features"],
        "legal": legal,
        "live": [i for i, row in enumerate(legal) if row],
        "samples": samples,
    }
    return {
        "problem": problem,
        "weights": rust["initial"],
        "backend": "gpu",
        "model_transfer": False,
    }


def serve(program, case):
    spec = request(case)
    p = subprocess.run(
        [program.resolve(), json.dumps(spec), "--serve"],
        input=b"",
        capture_output=True,
        check=False,
        timeout=120,
    )
    if p.returncode:
        sys.stderr.buffer.write(p.stderr[-1500:])
        raise ValueError("q_control failed")
    row = json.loads(p.stdout)
    require(row["problem"]["spec"] == spec, "q_control returned different inputs")
    require(
        row["backend"] == "gpu" and not row["model_transfer"], "resident GPU required"
    )
    require(row["build"]["checked_gradients"], "gradient guards required")
    return row


def canonical(record):
    import numpy as np

    p = record["problem"]
    s = p["spec"]
    n = len(p["features"])
    m = max(max(a, default=-1) for a in p["legal"]) + 1
    h = s["hidden"]
    require(n == len(p["legal"]) and n > 0 and m > 0, "bad observation dimensions")
    require(len(p["samples"]) == s["steps"] * s["batch"], "wrong sample count")
    require(
        p["live"] == [i for i, legal in enumerate(p["legal"]) if legal],
        "wrong live states",
    )
    for row in p["legal"]:
        require(
            len(set(row)) == len(row)
            and all(type(a) is int and 0 <= a < m for a in row),
            "bad order",
        )
    buffers = [json.dumps([s, p["legal"]], sort_keys=True).encode()]
    for name, x, shape in (
        ("weights", record["weights"], ((n + 1) * h + (h + 1) * m,)),
        ("features", p["features"], (n, n)),
    ):
        a = np.asarray(x, dtype="<f4")
        require(a.shape == shape and np.isfinite(a).all(), f"wrong {name}")
        buffers.append(a.tobytes())
    for row in p["samples"]:
        state, action, child = (row[k] for k in FIELDS[:3])
        require(
            all(type(i) is int for i in (state, action, child))
            and 0 <= state < n
            and 0 <= child < n
            and action in p["legal"][state],
            "bad sample index",
        )
        require(
            0 <= row["discount"] <= s["gamma"] + 1e-7
            and (p["legal"][child] or row["discount"] == 0),
            "bad discount",
        )
    values = np.asarray([[a[k] for k in FIELDS] for a in p["samples"]], dtype="<f4")
    require(np.isfinite(values).all(), "bad sample")
    return digest(b"".join(buffers + [values.tobytes()]))


def rates(case, rust):
    import numpy as np

    x = np.array(
        [0.002 if i % 3 == 0 else DEFAULT_RATE for i in range(2 * case["width"])],
        dtype=np.float32,
    )
    if rust is not None:
        require(
            np.array_equal(x, np.asarray(rust["rates"], dtype=np.float32)),
            "wrong two-group rates",
        )
    return x


def schedule(oracle, case, lr):
    import numpy as np

    n = case["next_step"]
    spec = request(case) | {"steps": n}
    controls = group_controls(spec, oracle.adam_schedule(n))
    controls[case["prefix"] : -1, 0] = np.tile(
        lr, (case["warmup_groups"] + case["timed_groups"]) // 2
    )
    return controls


def snapshot(jax, state, n):
    import numpy as np

    params, target, m, v, t = jax.device_get(state)
    require(int(t) == n, "clock drift")

    def flat(arrays):
        x = np.concatenate([a.ravel() for a in arrays])
        require(np.isfinite(x).all(), "non-finite optimizer state")
        return x

    require(np.any(flat(m) != 0) and np.any(flat(v) > 0), "Adam reset")
    return flat(params), flat(target)


def advance(record, case, lr, unroll, repeats):
    import control_jax as oracle
    import jax
    import numpy as np

    configure_jax(jax)
    gpu = jax.devices()[0]
    require(gpu.platform == "gpu", "expected JAX on GPU")
    (weights, groups, _, host), _ = oracle.prepare(
        record | {"jax_compact": False, "jax_powi": False}
    )
    require(host is None and len(groups) == 2, "two resident groups required")
    controls = schedule(oracle, case, lr)
    init, step = oracle.updates(request(case), checked=True, powi=True, controls=True)

    # No donation. The previous state must remain valid until all losses pass.
    def scan(state, rows, control):
        return jax.lax.scan(
            step, state, (rows, control), unroll=min(unroll, control.shape[0])
        )

    run = jax.jit(scan)
    rows2, rows1 = (jax.tree.map(lambda a, size=n: a[:size], groups[0]) for n in (2, 1))
    jax.block_until_ready((rows2, rows1))
    out = {
        "jax": jax.__version__,
        "numpy": np.__version__,
        "gpu": gpu.device_kind,
        "unroll": unroll,
        "controls_sha256": digest(controls.tobytes()),
        "trials": [],
    }

    def call(state, rows, offset, width):
        start = perf_counter_ns()
        # Only the global bias corrections and schedule are prepared on the host.
        block = jax.device_put(controls[offset : offset + width].copy())
        new, losses = run(state, rows, block)
        values = np.asarray(losses)
        jax.block_until_ready(new)
        require(np.isfinite(values).all(), "non-finite training loss")
        elapsed = perf_counter_ns() - start
        return new, values, elapsed

    for trial in range(repeats):
        state = jax.block_until_ready(init(weights))
        state, prefix, _ = call(state, rows2, 0, 2)
        params, target = snapshot(jax, state, 2)
        require(not np.array_equal(params, target), "prefix has no target lag")
        data = {"prefix_online": params, "prefix_target": target}
        blocks = [prefix]
        times = []
        width = case["width"]
        end = case["next_step"] - 1
        for i, offset in enumerate(range(2, end, width)):
            state, loss, ns = call(state, groups[i % 2], offset, width)
            blocks.append(loss)
            times.append(ns)
        data["online"], data["target"] = snapshot(jax, state, end)
        state, tail, _ = call(state, rows1, end, 1)
        data["next_online"], data["next_target"] = snapshot(jax, state, end + 1)
        data["losses"] = np.concatenate([*blocks, tail])
        require(len(data["losses"]) == end + 1, "wrong trajectory length")
        if trial:
            for k, a in data.items():
                require(np.array_equal(a, out[k]), f"JAX replay changed {k}")
        else:
            out.update({k: a.tolist() for k, a in data.items()})
        cold = case["warmup_groups"]
        warm = times[cold:]
        out["trials"].append(
            {
                "warmup_ns": times[:cold],
                "times_ns": warm,
                "median_ns": median(warm),
                "p95_ns": p95(warm),
            }
        )
    stats = gpu.memory_stats() or {}
    out["allocator"] = {
        k: stats[k]
        for k in (
            "bytes_in_use",
            "peak_bytes_in_use",
            "pool_bytes",
            "peak_pool_bytes",
            "num_allocs",
        )
        if k in stats
    }
    return out


def compare(rust, jax):
    import numpy as np
    from control_failure import first_difference

    metrics = {}
    length = len(rust["initial"])
    for index, name in enumerate(("gradient", "live")):
        fields = {}
        for key in ("losses", *KEYS):
            expected = (rust["next_step"],) if key == "losses" else (length,)
            source = np.asarray(rust[key], dtype=np.float64)
            require(
                source.shape == ((expected[0], 2) if key == "losses" else (2, length)),
                f"wrong Rust {key}",
            )
            actual = source[:, index] if key == "losses" else source[index]
            ref = np.asarray(jax[key], dtype=np.float64)
            require(
                ref.shape == expected
                and np.isfinite(ref).all()
                and np.isfinite(actual).all(),
                f"invalid {key}",
            )
            bad = ~np.isclose(actual, ref, rtol=RTOL, atol=ATOL)
            diff = np.abs(actual - ref)
            fields[key] = {
                "max_abs": float(diff.max()),
                "different": int(np.count_nonzero(bad)),
                "first": first_difference(actual, ref, key),
            }
        metrics[name] = {
            "close": all(v["different"] == 0 for v in fields.values()),
            "fields": fields,
        }
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=CASES)
    cli.add_argument("output", type=Path, help="new JSON report")
    cli.add_argument(
        "--values", type=Path, help="MCTS_LIVE_VALUES_PATH file or capture log"
    )
    cli.add_argument(
        "--program", type=Path, help="optional q_control executable for --serve"
    )
    cli.add_argument("--unroll", type=int, default=1)
    cli.add_argument(
        "--repeat", type=int, default=1, help="exact repeats within one process"
    )
    cli.add_argument(
        "--check", type=Path, help="compare an existing JAX report without starting JAX"
    )
    args = cli.parse_args()
    if args.output.exists() or not (args.values or args.program):
        cli.error("choose a new report and supply --values or --program or both")
    if args.check and (not args.values or args.program):
        cli.error("offline comparison expects --values and --check")
    case = design(args.task)
    require(
        1 <= args.unroll <= case["width"] and args.repeat >= 1, "bad unroll or repeat"
    )
    rust = read_values(args.values, case)
    if rust:
        require(
            rust["gamma"] == 0.95 and rust["learning_rate"] == DEFAULT_RATE,
            "wrong prefix",
        )
        record = values_record(rust, case)
        fingerprint = canonical(record)
    if args.program:
        served = serve(args.program, case)
        if rust:
            require(
                canonical(served) == fingerprint,
                "Rust inputs differ from the q_control replay",
            )
        else:
            record = served
            fingerprint = canonical(served)
    lr = rates(case, rust)
    if args.check:
        data = json.loads(args.check.read_bytes())
        require(
            data["case"] == case and data["input_sha256"] == fingerprint,
            "wrong recorded trajectory",
        )
    else:
        os.environ.setdefault("JAX_PLATFORMS", "cuda")
        os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("JAX_ENABLE_X64", "false")
        require(
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"].lower() == "false"
            and "--xla_gpu_deterministic_ops=true" in os.environ["XLA_FLAGS"].split(),
            "expected deterministic XLA and no preallocation",
        )
        data = advance(record, case, lr, args.unroll, args.repeat)
        data.update(
            case=case,
            input_sha256=fingerprint,
            affinity=sorted(os.sched_getaffinity(0)),
            source_sha256=digest((DRIVER / "control_jax.py").read_bytes()),
            served=bool(args.program),
            script_sha256=digest(Path(__file__).read_bytes()),
        )
    if rust:
        data.update(
            rust_sha256=digest(args.values.read_bytes()),
            atol=ATOL,
            rtol=RTOL,
            checks=compare(rust, data),
        )
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for r in data["trials"]:
        print(args.task, "median_ns", r["median_ns"], "p95_ns", r["p95_ns"])
    if rust:
        for name, r in data["checks"].items():
            print(
                args.task,
                name,
                "close",
                r["close"],
                "first_loss",
                r["fields"]["losses"]["first"],
                "max_abs",
                {k: v["max_abs"] for k, v in r["fields"].items()},
            )
        return int(not all(r["close"] for r in data["checks"].values()))
    print("No Rust values supplied. Replay sampled and timing unverified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
