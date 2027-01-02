"""Check the paired Rust comparison and join its two programs to warm CUDA traces."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[4] / "docs/performance/burn/profiling/a16-live-adam"
sys.path.insert(0, str(HERE.parent / "workspace"))
from export import publish
from perf import worker_pairs
from study import ROOT, STANDARD, digest

sys.path.insert(0, str(ROOT / "crates/bench/compare/cubecl"))
sys.path.insert(0, str(ROOT / "crates/bench/compare/training"))
import control_evidence
import control_table
from queue_traces import row as profile_row


def check(data, **expected):
    for name, value in expected.items():
        if data[name] != value:
            raise ValueError(f"mismatched {name}")


def trace_row(x, engine, arm):
    kernels = x["kernel_breakdown"]

    def group(prefix, field="calls"):
        return sum(v[field] for k, v in kernels.items() if k.startswith(prefix))

    checked = x["checked_kernels"]
    for prefix, count in checked.items():
        if count != group(prefix):
            raise ValueError(f"wrong count for {prefix}")
    check(x["kernels"], calls=group(""))
    memory = x["driver_memory"]
    if not all(v["complete"] for v in memory.values()):
        raise ValueError("incomplete driver memory trace")
    # These two symbol families identify main products on the recorded A16.
    # A different BLAS library can rename them, split them, or use other kernels.
    names = ("ampere_sgemm_", "gemmSN_NN")
    return (
        {"engine": engine}
        | profile_row(arm, x)
        | {
            "graph_launches": x["api"].get("cuGraphLaunch", {}).get("calls", 0),
            "graph_kernels": x["graph_nodes"]["kernel"]["calls"],
            "guards": checked["guard_"],
            "adam": checked["step_kernel_"],
            "grouped": checked["step_kernel_group_"],
            "a16_gemm": group(names),
            "context_sync": x["synchronization"].get("context", {}).get("calls", 0),
            "event_sync": x["synchronization"].get("event", {}).get("calls", 0),
            "dtoh_calls": x["transfers"]["dtoh"]["calls"],
            "dtoh_ns": x["transfers"]["dtoh"]["ns"],
            "device_bytes": memory["device"]["peak_bytes"],
            "pinned_bytes": memory["pinned"]["peak_bytes"],
            "copy_api_ms": x["api_groups"]["copy"]["total_ms"],
            "host_gaps_ms": x["host_api_gaps"]["total_ms"],
            "idle_ms": x["gpu_idle"]["total_ms"],
            "kernels_ms": x["kernels"]["total_ms"],
            "adam_ms": round(group("step_kernel_", "total_ms"), 6),
            "a16_gemm_ms": round(group(names, "total_ms"), 6),
        }
    )


def traces(folder, report, lake):
    common = {k: report[k] for k in ("workers", "accelerator", "affinity", "machine")}
    for engine in ("gradient", "burn"):
        replay = lake["replay_sha256"] if engine == "gradient" else None
        for arm, side in (("base", "reference"), ("live", "rust")):
            x = json.loads((folder / f"{arm}-{engine}.json").read_bytes())
            check(
                x,
                **common,
                scope="warm",
                backend="rust",
                operation="train",
                warmup=24,
                repeat=3,
                spec=lake["spec"] | {"engine": engine},
                build=lake["build"] | {"live_adam": arm == "live"},
                program_sha256=report[
                    "program_sha256" if arm == "live" else "reference_sha256"
                ],
                cubecl_environments={"rust": report["cubecl_environments"][side]},
                workload_sha256=lake["workload_sha256"],
            )
            common.setdefault("profiler", x["profiler"])
            replay = replay or x["replay_sha256"]
            check(x, replay_sha256=replay)
            size = x["repeat"] * x["spec"]["steps"] * 4
            if (
                set(x["transfers"]) != {"dtoh"}
                or x["transfers"]["dtoh"]["bytes"] != size
            ):
                raise ValueError("expected only resident fit loss downloads")
            yield trace_row(x, engine, arm)


def tables(folder):
    path = folder / "grad-35.json"
    timing = list(control_table.rows(path, "live-adam"))
    evidence = list(control_evidence.rows(path, 0.05))
    report = json.loads(path.read_bytes())
    check(
        report,
        peer="reference",
        workers=2,
        timing_scope="fresh_pairs",
        blocks=12,
        warmup=5,
        warmup_ms=2200,
        order_seed=238913,
        isolated_workers=True,
        first_operation="train",
        precondition_with_training=True,
        max_clock_spread=0.05,
        gates={"timing": True, "policy": False},
        calls_per_block={"train": 79, "infer": 151},
    )
    if report["program_sha256"] == report["reference_sha256"]:
        raise ValueError("expected two different executables")
    pairs = []
    trials = list(report["results"].values())
    for task, trial in zip(("lake", "cliff", "inventory"), trials, strict=True):
        check(
            trial,
            spec=STANDARD | {"task": task, "engine": "gradient", "group_steps": 35},
            backend="gpu",
            model_transfer=False,
            reference_build=trials[0]["reference_build"],
            reference_engine="gradient",
            reference_inference="graph",
            build=trial["reference_build"] | {"live_adam": True},
        )
        check(
            trial["reference_build"],
            debug_assertions=False,
            eager_cuda=True,
            live_adam=False,
        )
        pairs.extend(worker_pairs(report, trial, {"task": task}, ("live", "base")))
    profile = list(traces(folder, report, trials[0]))
    reports = [path] + [folder / f"{r['side']}-{r['engine']}.json" for r in profile]
    return {
        "inputs.csv": [{"report": p.name, "sha256": digest(p)} for p in reports],
        "timing.csv": timing,
        "evidence.csv": evidence,
        "pairs.csv": pairs,
        "traces.csv": profile,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "folder", type=Path, help="directory with five control JSON reports"
    )
    cli.add_argument("--write", type=Path, help="new output directory for a fresh run")
    args = cli.parse_args()
    if args.write and args.write.exists():
        cli.error("choose a new output directory")
    publish(tables(args.folder), bool(args.write), args.write or DOCS)
