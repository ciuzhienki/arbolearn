"""Validate complete single-gradient captures and export compact paired evidence."""

import argparse
import json
import re
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
GRADIENT = Path("crates/bench/compare/cubecl/gradient-roots")
PROJECT = next(p for p in HERE.parents if (p / GRADIENT / "tables.py").is_file())
sys.path.insert(0, str(PROJECT / GRADIENT))
from tables import (
    BASE,
    CASES,
    DOCS,
    PHASES,
    SINGLE,
    TASKS,
    check,
    control_evidence,
    control_table,
    counters,
    digest,
    gap,
    publish,
    trace_row,
    worker_pairs,
)

sys.path.insert(0, str(PROJECT / "crates/bench/compare/training"))
from control_metrics import ATOL, RTOL
from perf import evidence

ARMS = ("off", "dual", "single")
PANELS = {
    "pilot": ("dual", BASE, ("lake",), 2, 71307),
    "main-dual": ("dual", *CASES["main"]),
    "main-off": ("off", *CASES["main"]),
    "check-dqn-off": ("off", *CASES["check-dqn"]),
}
SIDES = (("single", "rust"), ("peer", "reference"))


def programs(folder):
    if (folder / "source.sha256").read_bytes() != (HERE / "single.sha256").read_bytes():
        raise ValueError("wrong source manifest")
    names = {}
    for line in (folder / "versions.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        arm = Path(name).name.removeprefix("q-one-")
        if (
            Path(name).name != "q-one-" + arm
            or arm in names
            or not re.fullmatch("[0-9a-f]{64}", sha)
        ):
            raise ValueError("invalid or repeated executable")
        names[arm] = sha
    if set(names) != set(ARMS) or len(set(names.values())) != len(ARMS):
        raise ValueError("expected three distinct executables")
    return names


def memory(read):
    cases = {arm: read("memory-" + arm) for arm in ARMS}
    ref = cases["off"]
    capacity = ref["samples"][0]["device_total_bytes"]
    # Two affine layers with biases. Lake has 16 input coordinates and four actions.
    count = 17 * BASE["hidden"] + 4 * (BASE["hidden"] + 1)
    for arm, record in cases.items():
        check(record, spec=BASE)
        samples = record["samples"]
        if [s["phase"] for s in samples] != PHASES:
            raise ValueError("memory phases changed")
        gaps = {}
        for key in ("online", "target"):
            x = ref["weights"][key]
            y = record["weights"][key]
            gaps[f"max_abs_{key}"] = gap(x, y)
            gaps[f"vs_dual_{key}"] = gap(cases["dual"]["weights"][key], y)
            if len(x) != count or any(
                abs(a - b) > ATOL + RTOL * abs(a) for a, b in zip(x, y, strict=True)
            ):
                raise ValueError(f"{arm} {key} outside the fixed Lake contract")
        for cell in samples:
            check(cell, device_total_bytes=capacity)
            if not 0 <= cell["device_free_bytes"] <= capacity:
                raise ValueError("invalid device observation")
            yield {
                "arm": arm,
                "phase": cell["phase"],
                "allocations": cell["gpu"]["number_allocs"],
                **counters(cell, samples[0]["device_free_bytes"]),
                **{
                    k: (v if cell["phase"] == "verified" else None)
                    for k, v in gaps.items()
                },
            }


def linked(report, binaries, arm, hardware):
    control_table.check_report(report)
    control_table.check_measurements(report)
    names = {"rust": binaries["single"], "reference": binaries[arm]}
    check(
        report,
        **hardware,
        program_sha256=names["rust"],
        reference_sha256=names["reference"],
        cubecl_environments={k: "q-control-" + v[:16] for k, v in names.items()},
        peer="reference",
        workers=2,
        isolated_workers=True,
        check_trace=True,
        check_repeats=True,
        timing_scope="fresh_pairs",
        pair_unit="process",
        warmup_source="self",
    )


def semantic(report, builds):
    check(
        report,
        blocks=1,
        warmup=1,
        warmup_ms=0,
        calls_per_block={"train": 3, "infer": 3},
        gates={"timing": False, "policy": False},
        first_operation="infer",
        precondition_with_training=False,
        diagnostics_enabled=False,
    )
    tasks = product(TASKS, ("dqn", "double", "returns"))
    for (task, method), trial in zip(tasks, report["results"].values(), strict=True):
        check(
            trial,
            spec=SINGLE | {"method": method, "task": task},
            backend="gpu",
            model_transfer=False,
            build=builds["single"],
            reference_build=builds["off"],
            reference_engine="burn",
            reference_inference="graph",
        )
        yield {
            "task": task,
            "method": method,
            "train_policy_pairs": len(trial["train"]["policy_disagreement_pairs"]),
            "infer_policy_pairs": len(trial["infer"]["policy_disagreement_pairs"]),
            "infer_max_abs_q": trial["infer"]["gap"]["max_abs_q"],
            **trial["train"]["gap"],
            **{"max_abs_" + k: v for k, v in trial["weight_gap"].items()},
        }


def trace(data, report, lake, hardware):
    check(
        data,
        **hardware,
        scope="warm",
        backend="rust",
        operation="train",
        workers=2,
        warmup=24,
        repeat=3,
        spec=BASE,
        build=lake["build"],
        workload_sha256=lake["workload_sha256"],
        replay_sha256=lake["replay_sha256"],
        program_sha256=report["program_sha256"],
        cubecl_environments={"rust": report["cubecl_environments"]["rust"]},
    )
    row = trace_row(data, "gradient", "single")
    steps = row["fits"] * BASE["steps"]
    # Five supervised products and two forward products on each successor branch.
    check(
        row,
        graph_launches=steps,
        guards=steps,
        adam=4 * steps,
        a16_gemm=9 * steps,
        dtoh_calls=steps,
        dtoh_bytes=4 * steps,
        launches=row["kernels"] - row["graph_kernels"] + steps,
    )
    check(data["checked_kernels"], first_kernel_=steps, refresh_kernel_=2 * steps)
    check(
        data["payload"],
        required_bytes={"htod": 0, "dtoh": 4 * steps},
        extra_bytes={"htod": 0, "dtoh": 0},
    )
    if set(data["transfers"]) != {"dtoh"} or any(
        k.startswith("select_kernel_") for k in data["kernel_breakdown"]
    ):
        raise ValueError("unexpected copy direction or dense materialization")
    return row | {
        "root_kernels": steps,
        "refresh_kernels": 2 * steps,
        "workload_sha256": lake["workload_sha256"],
        "replay_sha256": lake["replay_sha256"],
    }


def pairs(report, trial, key, images):
    rows = worker_pairs(report, trial, key, ("single", "peer"))
    for row, start in zip(rows, trial["starts"], strict=True):
        for label, side in SIDES:
            for lib in ("cuda", "cublas", "cublasLt"):
                image = start["cuda_libs"][side][lib]
                if not image or images.setdefault(lib, image) != image:
                    raise ValueError(f"missing or inconsistent {lib} images")
            row[f"{label}_setup_ns"] = start["setup_ns"][side]
            row[f"{label}_first_ns"] = start["first_ns"]["train"][side]
            # Keep the full training block behind a tail outlier auditable.
            diag = trial["train"]["diagnostics"][row["pair"] - 1]
            (threads,) = diag["blocks"][side]
            for metric in ("cpu_ms", "runnable_ms", "slices"):
                row[f"{label}_train_{metric}"] = sum(t[metric] for t in threads)
    return rows


def quality(report, trial, key, rows):
    row = evidence(report, trial, key, rows, prefix="single")
    row["replay_sha256"] = trial["replay_sha256"]
    for label, side in SIDES:
        for metric in ("reserved_bytes", "live_bytes"):
            row[f"{label}_{metric}"] = median(p[f"{label}_{metric}"] for p in rows)
        for metric in ("setup", "first"):
            row[f"{label}_{metric}_ms"] = (
                median(p[f"{label}_{metric}_ns"] for p in rows) / 1e6
            )
        row[f"{label}_loss_repeat_delta"] = trial["train"][side][
            "max_loss_repeat_delta"
        ]
    delta = [p["single_ready_ns"] - p["peer_ready_ns"] for p in rows]
    row["ready_paired_delta_ms"] = median(delta) / 1e6
    row["ready_slower"] = sum(d > 0 for d in delta)
    for field in ("setup", "first", "train_median"):
        row[f"{field}_paired_delta_ms"] = (
            median(p[f"single_{field}_ns"] - p[f"peer_{field}_ns"] for p in rows) / 1e6
        )
    for label, _ in SIDES:
        row[f"ready_if_{label}_first_ms"] = (
            median(d for d, p in zip(delta, rows, strict=True) if p["first"] == label)
            / 1e6
        )
    return row


def performance(report, trial, key):
    for op in ("train", "infer"):
        obs = control_table.observation(
            report, trial, op, "single", key["report"], control_table.device(report)
        )
        check(obs, clocks_matched=report["blocks"], clocks_missing=0)
        # Inference throughput counts live states and training counts transitions.
        # The pooled throughput always uses the median, including repeated P95 rows.
        for metric in control_evidence.METRICS:
            row = key | {"op": op, "calls": obs["repeat"]}
            for label, side in (("single", "rust"), ("peer", "peer")):
                row[f"{label}_us"] = obs[f"{side}_{metric}_us"]
                row[f"{label}_per_second"] = obs[f"{side}_per_second"]
                row[f"{label}_runnable_max"] = obs[f"{side}_runnable_max"]
            yield row | control_evidence.assess(
                report, trial[op], metric, 0.05, control=False
            )


def tables(folder):
    out = defaultdict(list)

    def read(name):
        path = folder / (name + ".json")
        out["inputs.csv"].append({"report": path.name, "sha256": digest(path)})
        return json.loads(path.read_bytes())

    binaries = programs(folder)
    out["programs.csv"] = [{"arm": arm, "sha256": binaries[arm]} for arm in ARMS]
    for name in ("source.sha256", "versions.sha256"):
        out["inputs.csv"].append({"report": name, "sha256": digest(folder / name)})
    out["memory.csv"] = list(memory(read))
    ref = read("semantic")
    hardware = {k: ref[k] for k in ("machine", "affinity", "accelerator")}
    linked(ref, binaries, "off", hardware)
    baseline = next(iter(ref["results"].values()))["reference_build"]
    check(
        baseline,
        root_gradient=False,
        single_root_gradient=False,
        eager_cuda=True,
        debug_assertions=False,
        checked_gradients=True,
        fusion=False,
        autotune=False,
        profile_graph=True,
        resident=True,
        cube_root=True,
        cube_adam=True,
        reuse_synced_scores=True,
    )
    builds = {
        arm: baseline
        | {"root_gradient": arm != "off", "single_root_gradient": arm == "single"}
        for arm in ARMS
    }
    out["semantic.csv"] = list(semantic(ref, builds))
    workloads = {}
    images = {}
    for name, (arm, spec, tasks, blocks, seed) in PANELS.items():
        report = read(name)
        linked(report, binaries, arm, hardware)
        check(
            report,
            blocks=blocks,
            warmup=3,
            warmup_ms=500,
            first_operation="train",
            precondition_with_training=True,
            diagnostics_enabled=True,
            max_clock_spread=0.05,
            order_seed=seed,
            gates={"timing": name != "pilot", "policy": False},
            calls_per_block={"train": 51, "infer": 101},
        )
        for task, trial in zip(tasks, report["results"].values(), strict=True):
            identity = {k: trial[k] for k in ("workload_sha256", "replay_sha256")}
            if any(not re.fullmatch("[0-9a-f]{64}", v) for v in identity.values()):
                raise ValueError("invalid workload or replay digest")
            check(
                trial,
                **workloads.setdefault((task, spec["method"]), identity),
                spec=spec | {"task": task},
                backend="gpu",
                model_transfer=False,
                build=builds["single"],
                reference_build=builds[arm],
                reference_engine="gradient",
                reference_inference="graph",
            )
            key = {"report": name, "task": task}
            rows = pairs(report, trial, key, images)
            out["pairs.csv"].extend(rows)
            out["quality.csv"].append(quality(report, trial, key, rows))
            out["evidence.csv"].extend(performance(report, trial, key))
            if name == "pilot":
                out["traces.csv"] = [
                    trace(read("trace-double-8"), report, trial, hardware)
                ]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path)
    cli.add_argument(
        "--write", type=Path, help="new output directory for a fresh comparison"
    )
    args = cli.parse_args()
    if args.write and args.write.exists():
        cli.error("choose a new output directory")
    publish(tables(args.reports), bool(args.write), args.write or DOCS / "single")
