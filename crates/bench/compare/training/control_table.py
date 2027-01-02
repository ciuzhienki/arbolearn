"""Export complete control.py JSON reports as the Burn comparison CSV.

Give each report a unique filename. The device comes from the recorded
backend and hardware. The CSV keeps both operations and all comparisons,
including regressions. A failed or inconclusive report stops the export.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from audits.control import (
    check_conditions,
    check_outputs,
    check_policy,
    check_recorded,
    check_trial,
    memory_evidence,
    same_value,
)
from audits.cpu import blocks as cpu_blocks
from control_config import boundary_label, workload_spec
from control_metrics import policy_summary

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _regression.paired import apply_holm, compare_blocks, summarize


def device(report):
    """Use only the measured host's metadata, never the export host."""
    backends = {trial["backend"] for trial in report["results"].values()}
    cards = report["accelerator"]
    if backends == {"cpu"} and cards is None:
        machine = report.get("machine")
        if isinstance(machine, str) and machine.strip().lower() not in {
            "",
            "unknown",
            "n/a",
        }:
            return machine.strip()
        raise ValueError("missing CPU machine architecture")
    if backends != {"gpu"} or not isinstance(cards, list) or not cards:
        raise ValueError("missing or conflicting backend and accelerator")
    # nvidia-smi lists every visible model. Its first row need not be the
    # worker's device when CUDA_VISIBLE_DEVICES changes the ordinal order.
    models = set()
    for line in cards:
        name, driver = next(csv.reader([line], skipinitialspace=True, strict=True))
        name = name.strip()
        if not name or name.lower() in {"unknown", "n/a"} or not driver.strip():
            raise ValueError("missing accelerator identity")
        models.add(name)
    if len(models) != 1:
        raise ValueError("ambiguous accelerator models")
    return models.pop()


def check_report(report):
    if (
        report.get("complete", True) is not True
        or report.get("status") in {"failed", "incomplete", "inconclusive"}
        or "failure" in report
        or report.get("timing_gate_status") in {"failed", "inconclusive"}
        or any(
            report.get(key)
            for key in (
                "clock_mismatches",
                "scheduler_mismatches",
                "cuda_libs_mismatches",
            )
        )
    ):
        raise ValueError("failed or inconclusive comparison")
    if not report["results"] or report["peer"] not in ("jax", "reference"):
        raise ValueError("missing trials or unknown comparison peer")
    unit = report["pair_unit"]
    timing = report["gates"]["timing"]
    if unit not in ("block", "process") or type(timing) is not bool:
        raise ValueError("invalid pairing metadata")
    if type(report["gates"].get("policy", False)) is not bool:
        raise ValueError("invalid policy gate")
    if "check_trace" in report and type(report["check_trace"]) is not bool:
        raise ValueError("invalid trace check")
    if timing:
        if report.get("check_trace") is False:
            raise ValueError("timing gate requires a trace check")
        if unit != "process":
            raise ValueError("timing gate requires process pairs")
        if plan := report.get("timing_gate_diagnostics"):
            tests = 4 * len(report["results"])
            if report["gates"].get("policy"):
                tests += 2 * len(report["policy"])
            if plan["pairs"] != report["blocks"] or plan["tests"] != tests:
                raise ValueError("incomplete timing gate comparisons")


def check_blocks(report, trial, op):
    """Reconstruct measured quantities from the per-worker nanoseconds."""
    count, repeat = report["blocks"], report["calls_per_block"][op]
    case = trial[op]
    if any(type(n) is not int or n < 1 for n in (count, repeat)):
        raise ValueError("invalid block or call count")
    if report["pair_unit"] == "process" and len(trial["starts"]) != count:
        raise ValueError("incomplete process pairs")
    units = (
        trial["spec"]["batch"] * trial["spec"]["steps"]
        if op == "train"
        else trial["host_head"][0]
    )
    samples = []
    for name in ("rust", report["peer"]):
        blocks = case[name]["blocks_ns"]
        if len(blocks) != count or any(
            len(block) != repeat or any(type(t) is not int or t <= 0 for t in block)
            for block in blocks
        ):
            raise ValueError(f"incomplete {op} timings for {name}")
        observed = summarize(blocks, units)
        for key in ("median_us", "p95_us", "per_second"):
            if not same_value(case[name][key], observed[key]):
                raise ValueError(f"inconsistent {op} {key} for {name}")
        if "pooled_p95" in case[name]:
            check_recorded(
                case[name]["pooled_p95"], observed["pooled_p95"], f"{op}.pooled_p95"
            )
        samples.append(blocks)
    check_conditions(report, case, count)
    check_outputs(report, trial, op)
    return compare_blocks(*samples)


def check_measurements(report):
    """Recompute the original Holm family and audit worker memory samples."""
    measured = []
    memory = {}
    seeds = set()
    for name, trial in report["results"].items():
        check_trial(report, trial)
        spec = trial["spec"]
        key = (spec["task"], spec["method"], spec["seed"])
        if key in seeds:
            raise ValueError("duplicate policy seed")
        seeds.add(key)
        for op in ("train", "infer"):
            measured.append((trial[op]["paired"], check_blocks(report, trial, op)))
        memory[name] = memory_evidence(report, trial)
    policy = policy_summary(report["results"].values(), report["peer"])
    gated = report["gates"]["timing"]
    family = [{"paired": pair} for _, pair in measured] if gated else []
    if report["gates"].get("policy"):
        family.extend(policy.values())
    apply_holm(dict(enumerate(family)))
    check_policy(report, policy)
    required = {"ratios", "interval", "median_ratio"}
    if gated:
        required.add("holm_p")
    for paired, observed in measured:
        for metric, expected in observed.items():
            row = paired[metric]
            for key in required | (expected.keys() & row.keys()):
                if key == "interval" and not gated and row[key] is None:
                    continue
                if not same_value(row[key], expected[key]):
                    raise ValueError(f"inconsistent {metric} {key}")
    return memory


def observation(report, trial, op, phase, tag, hardware):
    spec, case, peer = trial["spec"], trial[op], report["peer"]
    train = op == "train"
    jax = peer == "jax"
    if "jax_controls" in trial:
        controls = trial["jax_controls"]
        if type(controls) is not bool or (
            controls
            and not (
                jax
                and trial.get("jax_powi") is True
                and spec.get("group_steps")
                and spec.get("boundary") == "fit"
                and not trial.get("jax_static")
            )
        ):
            raise ValueError("inconsistent resident JAX control schedule")
    mode = "engine" if train else "inference"
    row = {
        "phase": phase,
        "trial": tag,
        "device": hardware,
        "workers": report["workers"],
        "task": spec["task"],
        "method": spec["method"],
        "seed": spec["seed"],
        "steps": spec["steps"],
        "batch": spec["batch"],
        "hidden": spec["hidden"],
        "op": op,
        "mode": spec[mode],
        "boundary": boundary_label(spec) if train else None,
        "peer": "jax" if jax else trial["reference_" + mode],
        "transfer_model": trial["model_transfer"] if train else None,
        "jax_unroll": trial["jax_unroll"] if train and jax else None,
        "static": trial["jax_static"] if train and jax else None,
        "repeat_check": report["check_repeats"],
        "sample": report["pair_unit"],
        "isolated": report["isolated_workers"],
        "warmup_ms": report["warmup_ms"],
        "checks": trial["build"]["checked_gradients"],
        "warmup": report["warmup"],
        "compact": trial["jax_compact"] if train and jax else None,
        "blocks": report["blocks"],
        "repeat": report["calls_per_block"][op],
    }
    sides = (("rust", "rust"), ("peer", peer))
    for prefix, name in sides:
        data, memory = case[name], trial["memory"][name]
        for key in ("median_us", "p95_us", "per_second"):
            row[f"{prefix}_{key}"] = data[key]
        row[f"{prefix}_setup_ms"] = trial["setup_ns"][name] / 1e6
        row[f"{prefix}_first_ms"] = data["first_ns"] / 1e6
        row[f"{prefix}_rss_mib"] = memory.get("peak_mib")
        row[f"{prefix}_gpu_mib"] = memory.get("gpu_resident_mib")
    for metric in ("median", "p95"):
        result = case["paired"][metric]
        row[metric + "_ratio"] = result["median_ratio"]
        bounds = result["interval"]
        low, high = bounds if bounds is not None else (None, None)
        row[metric + "_low"] = low
        row[metric + "_high"] = high
        row[metric + "_holm_p"] = (
            result["holm_p"] if report["gates"]["timing"] else None
        )
    row.update(
        max_abs_q=case["gap"]["max_abs_q"],
        max_abs_loss=case["gap"]["max_abs_loss"] if train else None,
        max_abs_weight=max(trial.get("weight_gap", {}).values(), default=None)
        if train
        else None,
        rust_repeat_dq=case["rust"]["max_repeat_delta"],
        peer_repeat_dq=case[peer]["max_repeat_delta"],
    )
    for key in ("mean", "start", "q_rmse"):
        row[key + "_delta"] = case["rust"]["quality"][key] - case[peer]["quality"][key]
    row.update(
        program=report["program_sha256"][:12],
        comparison=trial["jax"] if jax else report["reference_sha256"][:12],
        worker=report["jax_worker_sha256"][:12] if jax else None,
        row_losses=trial["build"].get("row_losses"),
        peer_row_losses=trial.get("reference_build", {}).get("row_losses"),
        powi=trial["jax_powi"] if train and jax else None,
        jax_controls=trial.get("jax_controls", False) if train and jax else None,
        replay=trial["replay_sha256"][:12],
        jax_cpu_async=trial.get("jax_cpu_async") if jax else None,
    )
    for prefix, name in sides:
        scheduler = case.get("scheduler", {}).get(name, {})
        for key in ("median", "max"):
            row[f"{prefix}_runnable_{key}"] = scheduler.get(key)
    for key in ("matched", "missing", "limit"):
        row["clocks_" + key] = case.get("clocks", {}).get(key)
    row["first_op"] = report["first_operation"]
    return row


def workloads(report):
    """Compare full identities even when an exported row shows only a prefix."""
    identities = {}
    for trial in report["results"].values():
        spec = trial["spec"]
        key = (spec["task"], spec["method"], spec["seed"])
        digest = trial["workload_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid workload identity for {key}")
        if key in identities:
            raise ValueError(f"duplicate workload for {key}")
        # The full replay is absent from the report. Cross-check the visible
        # fields too, so a stale digest cannot mask mismatched configurations.
        identities[key] = (
            digest,
            json.dumps(workload_spec(spec), allow_nan=False, sort_keys=True),
        )
    return identities


def rows(path, phase, expected=None, *, memory=False, cpu=False):
    with path.open(encoding="utf-8") as src:
        report = json.load(src)
    check_report(report)
    if expected is not None:
        current = workloads(report)
        if not expected:
            expected.update(current)
        elif current != expected:
            raise ValueError(
                "workload set or replay data differs from the first report"
            )
    hardware = device(report)
    samples = check_measurements(report)
    if memory:
        for name, trial in report["results"].items():
            base = observation(report, trial, "train", phase, path.stem, hardware)
            context = {
                key: base[key]
                for key in (
                    "phase",
                    "trial",
                    "device",
                    "workers",
                    "task",
                    "method",
                    "seed",
                    "steps",
                    "batch",
                    "hidden",
                    "boundary",
                    "transfer_model",
                    "static",
                    "jax_unroll",
                    "compact",
                    "powi",
                    "jax_controls",
                    "jax_cpu_async",
                    "first_op",
                    "sample",
                    "isolated",
                    "warmup",
                    "warmup_ms",
                    "blocks",
                    "program",
                    "comparison",
                    "worker",
                    "replay",
                )
            }
            context.update(
                engine=trial["spec"]["engine"],
                inference=trial["spec"]["inference"],
                peer=report["peer"],
                peer_engine=trial.get("reference_engine"),
                peer_inference=trial.get("reference_inference"),
                train_repeat=report["calls_per_block"]["train"],
                infer_repeat=report["calls_per_block"]["infer"],
            )
            for sample in samples[name]:
                yield context | sample
        return
    for op in ("train", "infer"):
        for trial in report["results"].values():
            row = observation(report, trial, op, phase, path.stem, hardware)
            if cpu:
                yield from cpu_blocks(trial[op], report["peer"], row)
            else:
                yield row


def cell(value):
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite CSV value")
        return format(value, ".7g")
    return value


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", required=True, type=str.strip)
    table_type = cli.add_mutually_exclusive_group()
    table_type.add_argument(
        "--cpu-conditions",
        action="store_true",
        help="Export individual timing blocks and any pinned CPU observations.",
    )
    table_type.add_argument(
        "--memory",
        action="store_true",
        help="Export memory coverage and paired ratios once per trial and counter.",
    )
    cli.add_argument(
        "--same-workloads",
        action="store_true",
        help="Require the same tasks, updates, inputs and initial weights across reports. "
        "Engines, inference paths and synchronization boundaries may vary.",
    )
    cli.add_argument("reports", nargs="+", type=Path)
    args = cli.parse_args(argv)
    if not args.phase:
        cli.error("empty phase")
    if len({path.stem for path in args.reports}) != len(args.reports):
        cli.error("duplicate trial name")
    # Keep only the summaries. Validate the last input before emitting even
    # the header, so a failed multi-file export cannot look like a short run.
    if args.same_workloads and len(args.reports) < 2:
        cli.error("--same-workloads requires at least two reports")
    expected = {} if args.same_workloads else None
    table = []
    for path in args.reports:
        try:
            for row in rows(
                path, args.phase, expected, memory=args.memory, cpu=args.cpu_conditions
            ):
                table.append({k: cell(v) for k, v in row.items()})
        except (
            OSError,
            ArithmeticError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            csv.Error,
        ) as e:
            cli.error(f"{path.name}: invalid control report ({e})")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    main()
