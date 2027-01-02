"""Recompute paired Q comparisons from complete control.py reports."""

import argparse
import json
import shlex
import sys
from pathlib import Path
from statistics import median

from export import publish
from study import (
    DOCS,
    DRIVER,
    QMEM,
    ROOT,
    TASKS,
    TRIALS,
    arguments,
    certificates,
    records,
)
from study import digest as file_hash

sys.path.insert(0, str((ROOT / DRIVER).parent))
import control_table as table
from _timing import p95
from control_config import jax_options, pair_order, settings
from control_options import measurement_settings, options

OPS = ("train", "infer")


def command(name, experiment=QMEM):
    return shlex.join(
        [
            "python3",
            "-B",
            str(DRIVER),
            *arguments(name, Path(experiment.directory), experiment=experiment),
        ]
    )


def metadata(spec):
    fields = (
        "task",
        "method",
        "seed",
        "steps",
        "batch",
        "hidden",
        "sync",
        "engine",
        "group_steps",
        "defer_losses",
    )
    return {k: spec.get(k) for k in fields}


def worker_pairs(report, trial, key, labels=("lt", "peer")):
    sides = ("rust", report["peer"])
    order = pair_order(report["blocks"], report["order_seed"])
    rows = []
    for i, (reverse, start) in enumerate(zip(order, trial["starts"], strict=True)):
        if start["first"] != sides[reverse]:
            raise ValueError("unexpected worker order")
        row = key | {
            "pair": i + 1,
            "first": labels[reverse],
            "train_disagreements": len(start["policy_difference"]["train"]["states"]),
            "infer_disagreements": len(start["policy_difference"]["infer"]["states"]),
        }
        for label, name in zip(labels, sides, strict=True):
            setup = start["setup_ns"][name]
            row[f"{label}_ready_ns"] = setup + start["first_ns"]["train"][name]
            for metric in ("peak_mib", "gpu_resident_mib"):
                row[f"{label}_{metric}"] = start["memory"][name][metric]
            for op in OPS:
                case = trial[op]
                series = case[name]
                warm = series["warmup_ns"][i]
                (condition,) = case["diagnostics"][i]["conditions"][name]
                if (
                    len(warm) != report["warmup"]
                    or warm[0] != start["first_ns"][op][name]
                    or condition["ns"] < report["warmup_ms"] * 1_000_000
                ):
                    raise ValueError("inconsistent warmup")
                block = series["blocks_ns"][i]
                for metric, calc in (("median", median), ("p95", p95)):
                    row[f"{label}_{op}_{metric}_ns"] = calc(block)
                for suffix in ("before", "after"):
                    row[f"{label}_{op}_mhz_{suffix}"] = condition[f"sm_mhz_{suffix}"]
            # Burn's service allocator is distinct from the process GPU sample.
            if name != "jax":
                usage = trial["infer"]["diagnostics"][i]["after"][name]["allocator"]
                for metric in ("live_bytes", "reserved_bytes"):
                    row[f"{label}_{metric}"] = usage[metric]
            else:
                row[f"{label}_live_bytes"] = row[f"{label}_reserved_bytes"] = None
        rows.append(row)
    return rows


def evidence(report, trial, key, pairs, prefix="lt"):
    out = key | {
        "pairs": len(pairs),
        "workers": report["workers"],
        "warmup": report["warmup"],
        "warmup_ms": report["warmup_ms"],
        "timing_gate": report["gates"]["timing"],
        "program_sha256": report["program_sha256"],
        "comparison_sha256": report.get("reference_sha256")
        or report["jax_worker_sha256"],
    }
    for label, side in ((prefix, "rust"), ("peer", report["peer"])):
        ready = median(p[f"{label}_ready_ns"] for p in pairs)
        if ready != trial["ready_ns"][side]:
            raise ValueError("incorrect median of setup plus first fit")
        out[f"{label}_ready_ms"] = ready / 1e6
        for metric in ("peak_mib", "gpu_resident_mib"):
            out[f"{label}_{metric}"] = trial["memory"][side][metric]
        for op, stage in (("infer", "initial"), ("train", "trained")):
            for metric in ("mean", "start", "q_rmse"):
                out[f"{label}_{stage}_{metric}"] = trial[op][side]["quality"][metric]
    for op in OPS:
        disagree = [
            i
            for i, s in enumerate(trial["starts"])
            if s["policy_difference"][op]["states"]
        ]
        if disagree != trial[op]["policy_disagreement_pairs"]:
            raise ValueError("inconsistent action comparison")
        out[f"{op}_disagreement_pairs"] = len(disagree)
        out[f"{op}_max_abs_q"] = trial[op]["gap"]["max_abs_q"]
    out["max_abs_loss"] = trial["train"]["gap"]["max_abs_loss"]
    out.update({f"max_abs_{k}": trial["weight_gap"][k] for k in ("online", "target")})
    out["workload_sha256"] = trial["workload_sha256"]
    return out


def timing(report, trial, key, op, prefix="lt"):
    obs = table.observation(
        report, trial, op, "workspace", key["report"], table.device(report)
    )
    case = trial[op]
    if obs["clocks_matched"] != report["blocks"] or obs["clocks_missing"]:
        raise ValueError("missing or mismatched SM clocks")
    out = key | {"op": op, "pairs": report["blocks"], "calls": obs["repeat"]}
    for label, arm in ((prefix, "rust"), ("peer", "peer")):
        for metric in ("median_us", "p95_us", "per_second", "runnable_max"):
            out[f"{label}_{metric}"] = obs[f"{arm}_{metric}"]
    for metric in ("median", "p95"):
        block = case["paired"][metric]
        out[f"{metric}_regression"] = block["regression"]
        out[f"{metric}_ratio"] = block["median_ratio"]
        out[f"{metric}_slower_pairs"] = sum(r > 1 for r in block["ratios"])
        out[f"{metric}_low"] = obs[f"{metric}_low"]
        out[f"{metric}_high"] = obs[f"{metric}_high"]
        out[f"{metric}_holm_p"] = obs[f"{metric}_holm_p"]
        low, high = block.get("family_interval") or (None, None)
        out[f"{metric}_family_low"] = low
        out[f"{metric}_family_high"] = high
    return out


def verify(report, name, hashes, jax_worker, experiment=QMEM):
    trial = experiment.trials[name]
    args = options(arguments(name, experiment=experiment))
    peer = "jax" if trial.jax else "reference"
    expected = measurement_settings(args) | {
        "peer": peer,
        "workers": args.workers,
        "check_trace": args.check_trace,
        "check_repeats": args.check_repeats,
        "gates": {"timing": args.gate, "policy": args.policy_gate},
        "program_sha256": hashes[args.program.name],
    }
    if trial.jax:
        expected["jax_worker_sha256"] = jax_worker
    else:
        expected["reference_sha256"] = hashes[args.reference.name]
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"{name} mismatched {key}")
    if tuple(t["spec"]["task"] for t in report["results"].values()) != TASKS:
        raise ValueError(f"{name} wrong tasks or order")
    for result in report["results"].values():
        spec = result["spec"]
        configured = settings(args, spec["task"], args.method[0], args.seed[0])
        if spec != configured | {"gamma": 0.95, "rate": 0.004}:
            raise ValueError(f"{name} mismatched workload")
        if (
            result["backend"] != "gpu"
            or result["model_transfer"]
            or result["build"]["debug_assertions"]
        ):
            raise ValueError("expected release GPU with resident model")
        if trial.jax:
            if any(result[k] != v for k, v in jax_options(args).items()):
                raise ValueError("incorrect JAX fit")
        elif (
            result["reference_engine"] != args.engine
            or result["reference_inference"] != args.inference
            or result["reference_build"] != result["build"]
        ):
            raise ValueError("baseline build or boundary mismatch")
    table.check_report(report)
    return table.check_measurements(report)


def tables(folder, names):
    if len(names) != len(set(names)):
        raise ValueError("duplicate comparison")
    hashes = certificates(folder, {"baseline"} | {TRIALS[name].arm for name in names})
    sources = records(folder / "files.txt")
    return comparisons(
        folder,
        QMEM._replace(trials={n: TRIALS[n] for n in names}),
        hashes,
        sources["bench/compare/training/control_jax.py"],
    )


def comparisons(folder, experiment, hashes, jax_worker, *, extend_pairs=None):
    """Keep each report's original gate family while sharing the paired audit."""
    times, quality, pairs, runs = [], [], [], []
    workloads = {}
    for name, t in experiment.trials.items():
        path = folder / (name + ".json")
        report = json.loads(path.read_bytes())
        memory = verify(report, name, hashes, jax_worker, experiment)
        ids = table.workloads(report)
        common = {
            "report": name,
            "version": t.version,
            "panel": t.panel,
            "peer": t.peer,
        }
        results = report["results"]
        runs.append(
            common
            | {
                "input_sha256": file_hash(path),
                "device": table.device(report),
                "accelerator": " / ".join(report["accelerator"]),
                "jax_version": next(iter(results.values())).get("jax"),
                "order_seed": report["order_seed"],
                "pairs_per_task": report["blocks"],
                "command": command(name, experiment),
            }
        )
        for task_name, trial in results.items():
            evidence_counts = {
                m["metric"]: m["paired_observed"] for m in memory[task_name]
            }
            if any(
                evidence_counts[metric] != report["blocks"]
                for metric in ("peak_mib", "gpu_resident_mib")
            ):
                raise ValueError(f"missing memory in {name} {task_name}")
            spec = trial["spec"]
            digest, layout = ids[spec["task"], spec["method"], spec["seed"]]
            if workloads.setdefault(layout, digest) != digest:
                raise ValueError(
                    "different replay or initial model for the same workload"
                )
            key = common | metadata(spec)
            rows = worker_pairs(report, trial, key, (experiment.prefix, "peer"))
            if extend_pairs is not None:
                extend_pairs(report, trial, rows)
            pairs.extend(rows)
            quality.append(evidence(report, trial, key, rows, experiment.prefix))
            times.extend(
                timing(report, trial, key, op, experiment.prefix) for op in OPS
            )
    return {
        "runs.csv": runs,
        "timing.csv": times,
        "quality.csv": quality,
        "pairs.csv": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="qmem directory with hashes.txt and files.txt"
    )
    parser.add_argument("--trial", action="append", choices=list(TRIALS))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--dest", type=Path, default=DOCS)
    args = parser.parse_args()
    if args.trial and args.dest == DOCS:
        parser.error("partial comparison requires an independent --dest")
    publish(tables(args.folder, args.trial or list(TRIALS)), args.write, args.dest)
