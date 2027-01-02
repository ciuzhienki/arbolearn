"""Review saved Rust/JAX process pairs offline. Run from the repository root."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from statistics import median

import live_jax as live
import numpy as np
from control_config import call, process
from control_config import read as header
from live_jax import digest, p95, require
from measure import PANELS, paths

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace.controls import SOURCE

SHARED = [
    "controls_sha256",
    "source_sha256",
    "script_sha256",
    "affinity",
    "gpu",
    "jax",
    "numpy",
]
CHILD = re.compile(r"CHILD (\d+) (\d+) kiB \{([\d, ]+)\} [\d.]+ s")


def projection(rust, peer, model, judge):
    """Project both f32 models with one f64 CPU path. Evaluate the policy in Rust."""
    import control_jax as oracle

    features = np.array(rust["features"], np.float32).astype(np.float64)
    legal = [(i, row) for i, row in enumerate(rust["legal"]) if row]
    actions = max(max(row) for _, row in legal) + 1

    def scores(weights):
        w = np.asarray(weights, "<f4").astype(np.float64)
        unpacked = oracle.unpack(w, len(features), rust["hidden"], actions)
        q = np.asarray(model(unpacked, features))
        require(q.dtype == np.float64 and np.isfinite(q).all(), "bad projection")
        return [q[i, row] for i, row in legal]

    def score(rows):
        return call(judge, {"score": [row.tolist() for row in rows]})

    def compare(key):
        left, right = scores(rust[key][1]), scores(peer[key])
        rows = list(zip(legal, left, right, strict=True))
        changed = [i for (i, _), a, b in rows if a.argmax() != b.argmax()]
        gap = max(float(np.abs(a - b).max()) for _, a, b in rows)
        return {
            "states": len(rows),
            "changed_states": changed,
            "max_abs_q": gap,
            "rust": score(left),
            "jax": score(right),
        }

    return {k: compare(k) for k in ("online", "target", "next_online")}


def child(line):
    match = CHILD.fullmatch(line)
    require(match and int(match[2]) > 0, "bad CHILD record")
    return int(match[1]), int(match[2]), [int(i) for i in match[3].split(",")]


def timings(ns, size):
    ok = len(ns) == size and all(type(t) is int and t > 0 for t in ns)
    require(ok, "invalid group timings")
    return ns


def read_rust(path, case, tag):
    lines = path.read_text().splitlines()
    (record,) = (s for s in lines if "MCTS_LIVE_" in s)
    row = json.loads(record.split(f"MCTS_LIVE_{tag} ", 1)[1])
    row["method"] = row["method"].lower()
    require(all(row[k] == v for k, v in case.items()), "wrong Rust case")
    require(row["verified" if tag == "SOLO" else "close"] is True, "unverified Rust")
    code, rss, cpus = child(lines[-1])
    passed = any(s.startswith("test result: ok. 1 passed; 0 failed;") for s in lines)
    require(code == 0 and passed, "Rust child failed")
    if tag == "SOLO":
        timings(row["warmup_ns"], case["warmup_groups"])
        ns = row["times_ns"]
    else:
        ns = [t for _, t in row["gradient_live_ns"]]  # columns: gradient, live
    return timings(ns, case["timed_groups"]), rss, cpus


def read_jax(path, log, case, rust, repeats):
    data, task = json.loads(path.read_bytes()), case["task"]
    checks = live.compare(rust, data)
    require((data["rtol"], data["atol"]) == (live.RTOL, live.ATOL), "wrong tolerance")
    require(data["checks"] == checks, "saved gate disagrees with the samples")
    require(data["case"] == case and len(data["trials"]) == repeats, "wrong JAX run")
    expected = []
    for t in data["trials"]:
        timings(t["warmup_ns"], case["warmup_groups"])
        ns = timings(t["times_ns"], case["timed_groups"])
        mid, tail = median(ns), p95(ns)
        require((mid, tail) == (t["median_ns"], t["p95_ns"]), "wrong latency")
        expected.append(f"{task} median_ns {mid} p95_ns {tail}")
    for name, arm in checks.items():
        gaps = {k: v["max_abs"] for k, v in arm["fields"].items()}
        first = arm["fields"]["losses"]["first"]
        result = f"close {arm['close']} first_loss {first} max_abs {gaps}"
        expected.append(f"{task} {name} {result}")
    # solo_jax saves a later trajectory only where it differs from the first.
    same = not any(t["changed"] for t in data["trials"][1:])
    *lines, last = log.read_text().splitlines()
    require(same and lines == expected, "JAX log or repeat disagrees")
    code, rss, cpus = child(last)
    failed = not all(arm["close"] for arm in checks.values())
    require(code == int(failed), "exit status disagrees with the gate")
    require(cpus == data["affinity"], "wrong JAX affinity")
    return data, checks["live"], rss, same


def inspect_files(panel, folder, anchor_sha):
    reports, names = paths(panel, folder)
    wanted = {path for group in names.values() for path in group}
    if panel == 61:
        log = reports / "rust-values.sha256"
        wanted.add(log)
        sums = [s.split()[0] for s in log.read_text().splitlines()]
        require(sums == [anchor_sha] * len(names), "Rust drift")
    found = {p for p in folder.rglob("*") if p.is_file()}
    require(found == wanted, f"wrong files {sorted(found ^ wanted)}")
    return names


def read(panel, folder, anchors, program):
    import control_jax as oracle
    import jax

    require(jax.default_backend() == "cpu", "expected offline CPU")
    jax.config.update("jax_enable_x64", True)
    task = PANELS[panel][0]
    case = live.design(task)
    anchor = anchors / f"{task}-59.json"
    rust, anchor_sha = live.read_values(anchor, case), digest(anchor.read_bytes())
    controls = live.schedule(oracle, case, live.rates(case, rust))
    spec = live.request(case)
    input_sha = live.canonical(live.values_record(rust, case))
    names = inspect_files(panel, folder, anchor_sha)
    model = jax.jit(oracle.network)
    with process([program, json.dumps(spec | {"engine": "burn"}), "--serve"]) as judge:
        data = header(judge)
        # The scoring worker is CPU only. Its features and legal orders must match.
        for k in ("features", "legal"):
            require(data["problem"][k] == rust[k], f"wrong judge {k}")
        return analyze(
            case,
            panel,
            names,
            model,
            judge,
            rust,
            anchor_sha,
            input_sha,
            digest(controls.tobytes()),
        )


def analyze(case, panel, names, model, judge, rust, anchor_sha, input_sha, control_sha):
    _, _, repeats, unroll, mode, tag = PANELS[panel]
    rows, shared = [], None
    for i, group in names.items():
        rust_log, jax_log, report = group
        rust_ns, rust_rss, cpus = read_rust(rust_log, case, tag)
        data, gate, jax_rss, same = read_jax(report, jax_log, case, rust, repeats)
        hashes = data["input_sha256"], data["rust_sha256"]
        require(hashes == (input_sha, anchor_sha), "wrong inputs")
        settings = data["unroll"], data.get("xla_mode")
        require(settings == (unroll, mode), "wrong JAX settings")
        env = {k: data[k] for k in SHARED}
        shared = shared or env
        require(env == shared and cpus == env["affinity"], "environment changed")
        fields = gate["fields"]
        arrays = [np.asarray(data[k], "<f4") for k in ("losses", *live.KEYS)]
        require(data["controls_sha256"] == control_sha, "wrong control schedule")
        expected = SOURCE["control_jax.py"]
        require(data["source_sha256"] == expected, "different JAX source")
        if mode:
            require(data["other_xla_flags_sha256"] == digest(b""), "extra XLA flags")
        rows.append(
            {
                "panel": panel,
                "pair": i,
                "rust_ns": rust_ns,
                "jax_ns": data["trials"][0]["times_ns"],
                "rust_rss_kib": rust_rss,
                "jax_rss_kib": jax_rss,
                "pass_gate": gate["close"],
                "first_bad": (fields["losses"]["first"] or {}).get("step"),
                "peak_loss": fields["losses"]["max_abs"],
                "peak_weight": max(fields[k]["max_abs"] for k in live.KEYS),
                "trajectories": repeats,
                "repeat_same": same,
                "trajectory": digest(b"".join(a.tobytes() for a in arrays)),
                "input_sha256": input_sha,
                "policy": projection(rust, data, model, judge),
                "environment": env,
            }
        )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path, help="CPU q_control program")
    cli.add_argument("anchors", type=Path)
    cli.add_argument("output", type=Path)
    for panel in PANELS:
        cli.add_argument(f"panel{panel}", type=Path)
    args = cli.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    results = []
    for panel in PANELS:
        results.extend(
            read(
                panel,
                getattr(args, f"panel{panel}"),
                args.anchors,
                args.program.resolve(strict=True),
            )
        )
    with args.output.open("x") as out:
        for row in results:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
