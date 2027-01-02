"""Review a balanced set of workers, checking the saved trajectory before reporting."""

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median

from run import orders, rust

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_jax as live
from live_jax import digest, p95, require
from summary import check_peer, ratios, times, valid_block


def validate(design, trials):
    arms = design["arms"]
    count = design["repeats"]
    case = live.design(design["task"])
    require(("jax4" in arms) == ("jax" in design), "wrong JAX metadata")
    for key in ("anchor", "inputs"):
        token = design[key]
        require(
            len(token) == 64 and all(c in "0123456789abcdef" for c in token),
            f"bad {key} digest",
        )
    expected = list(orders(arms, count))
    require(len(trials) == len(expected), "incomplete panel")
    for trial, order in zip(trials, expected, strict=True):
        require(list(trial) == list(order), "shuffled or missing process")
        if "jax4" in order:
            check_peer(trial["jax4"], design["inputs"])
        for row in trial.values():
            for field in ("maxrss_kib", "elapsed_ns"):
                n = row[field]
                require(type(n) is int and n > 0, f"wrong {field}")
            require(row["ok"] is True, "numerical comparison failed")
            for name in ("timed", "warmup"):
                samples = row[name]
                require(valid_block(samples, case[name + "_groups"]), "invalid timings")
            require(
                sum(row["timed"] + row["warmup"]) <= row["elapsed_ns"], "bad wall time"
            )
    return case


def summarize(panel):
    design, trials = panel["design"], panel["trials"]
    case = validate(design, trials)
    blocks = {arm: [t[arm]["timed"] for t in trials] for arm in design["arms"]}
    results = {}
    for arm, group in blocks.items():
        peak = [t[arm]["maxrss_kib"] / 1024 for t in trials]
        results[arm] = times(group, case) | {
            "rss_mib": {"median": median(peak), "max": max(peak)}
        }
    effects = {
        f"{x}/{y}": ratios(blocks[x], y_data)
        for i, (y, y_data) in enumerate(blocks.items())
        for x in list(blocks)[i + 1 :]
    }
    report = {"arms": results, "ratios": effects}
    if "jax4" in blocks:
        peers = [trial["jax4"] for trial in trials]
        scores = [v for p in peers for v in p["policy"].values()]
        report["jax4"] = {
            "trajectories": len({r["trajectory"] for r in peers}),
            "peak_loss": max(r["peak_loss"] for r in peers),
            "peak_weight": max(r["peak_weight"] for r in peers),
            "peak_q": max(r["max_abs_q"] for r in scores),
            "changed_state_checks": sum(len(r["changed_states"]) for r in scores),
        }
    return report


def check_jax(data, anchor, ref, case, inputs, *, source=None, require_close=True):
    import control_jax as oracle
    import numpy as np
    from pairs import SHARED, SOURCE

    require(data["case"] == case and len(data["trials"]) == 1, "different JAX case")
    require((data["unroll"], data["xla_mode"]) == (4, "default"), "different scan")
    require(data["rust_sha256"] == anchor, "different Rust anchor")
    require(data["input_sha256"] == inputs, "different inputs")
    schedule = live.schedule(oracle, case, live.rates(case, ref))
    require(data["controls_sha256"] == digest(schedule.tobytes()), "different schedule")
    expected = SOURCE["control_jax.py"] if source is None else source
    require(data["source_sha256"] == expected, "different JAX worker")
    require(
        (data["atol"], data["rtol"]) == (live.ATOL, live.RTOL), "different tolerances"
    )
    checks = live.compare(ref, data)
    require(checks == data["checks"], "stale comparisons")
    if require_close:
        require(all(arm["close"] for arm in checks.values()), "trajectory diverged")
    fields = checks["live"]["fields"]
    arrays = [np.asarray(data[k], "<f4") for k in ("losses", *live.KEYS)]
    return {k: data[k] for k in SHARED} | {
        "trajectory": digest(b"".join(v.tobytes() for v in arrays)),
        "peak_loss": fields["losses"]["max_abs"],
        "peak_weight": max(fields[k]["max_abs"] for k in live.KEYS),
    }


def quality(program, case, reference, rows):
    import control_jax as oracle
    import jax
    from control_config import process
    from control_config import read as header
    from pairs import projection

    require(program and jax.default_backend() == "cpu", "CPU scoring worker required")
    jax.config.update("jax_enable_x64", True)
    spec = live.request(case) | {"engine": "burn"}
    model = jax.jit(oracle.network)
    with process([program, json.dumps(spec), "--serve"]) as judge:
        data = header(judge)
        for key in ("features", "legal"):
            require(data["problem"][key] == reference[key], "wrong scoring task")
        for row in rows:
            row["policy"] = projection(reference, row.pop("weights"), model, judge)


def read(root, anchor, arms, count, program):
    os.environ["JAX_PLATFORMS"] = "cpu"
    raw = anchor.read_bytes()
    task = json.loads(raw)["task"]
    case = live.design(task)
    ref = live.read_values(anchor, case)
    inputs = live.canonical(live.values_record(ref, case))
    design = {
        "task": task,
        "repeats": count,
        "arms": arms,
        "anchor": digest(raw),
        "inputs": inputs,
    }
    lines = (root / "orders.jsonl").read_text().splitlines()
    meta = iter(json.loads(line) for line in lines)
    trials, peers = [], []
    for i, order in enumerate(orders(arms, count), 1):
        trial = {}
        for name in order:
            key = f"{i:02}-{name}"
            m = next(meta, None)
            require(m and m["name"] == key and m["order"] == list(order), "wrong order")
            require(m["code"] == 0 and m["ok"] is True, f"{key} failed validation")
            log = root / (key + ".log")
            data = json.loads((root / (key + ".json")).read_bytes())
            if name == "jax4":
                require(len(data["trials"]) == 1, "expected one JAX process sample")
                peer = check_jax(data, design["anchor"], ref, case, inputs)
                peer["weights"] = {k: data[k] for k in live.KEYS}
                peers.append(peer)
                data = data["trials"][0]
                block = data["times_ns"]
                require(not data["changed"], "expected one JAX fit")
                require(
                    (median(block), p95(block)) == (data["median_ns"], data["p95_ns"]),
                    "wrong JAX time",
                )
                require(
                    f"{task} median_ns {median(block)} p95_ns {p95(block)}"
                    in log.read_text().splitlines(),
                    "different JAX log",
                )
            else:
                require(data == rust(log), "mismatched Rust output")
                require(data["verified"] is True, "unverified Rust fit")
                require({k: data[k] for k in case} == case, "different Rust case")
            trial[name] = {
                "maxrss_kib": m["maxrss_kib"],
                "elapsed_ns": m["elapsed_ns"],
                "ok": m["ok"],
                "timed": data["times_ns"],
                "warmup": data["warmup_ns"],
            }
        trials.append(trial)
    require(next(meta, None) is None, "extra processes")
    if peers:
        from pairs import SHARED

        # XLA can change reduction order across processes. Preserve each
        # trajectory and independently score it before comparing timings.
        design["jax"] = settings = {k: peers[0][k] for k in SHARED}
        for peer in peers:
            require(
                {k: peer.pop(k) for k in SHARED} == settings, "different JAX runtime"
            )
        quality(program, case, ref, peers)
        for peer, trial in zip(peers, trials, strict=True):
            trial["jax4"].update(peer)
    validate(design, trials)
    return {"design": design, "trials": trials}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    parser = cli.add_subparsers(dest="cmd", required=True)
    save = parser.add_parser(
        "save", help="validate raw outputs and write a compact panel"
    )
    save.add_argument("folder", type=Path)
    save.add_argument("anchor", type=Path)
    save.add_argument("archive", type=Path)
    save.add_argument("arms", nargs="+")
    save.add_argument(
        "--program", type=Path, help="CPU q_control for JAX policy checks"
    )
    save.add_argument("--repeats", type=int, default=2)
    check = parser.add_parser("summary", help="recompute timings from a compact panel")
    check.add_argument("archive", type=Path)
    args = cli.parse_args()
    if args.cmd == "save":
        panel = read(args.folder, args.anchor, args.arms, args.repeats, args.program)
        with args.archive.open("x") as output:
            print(
                json.dumps(panel, allow_nan=False, separators=(",", ":")), file=output
            )
    else:
        panel = json.loads(args.archive.read_bytes())
    print(json.dumps(summarize(panel), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
