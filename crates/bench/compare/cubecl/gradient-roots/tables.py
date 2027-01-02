"""Join paired process samples, A16 node traces, and CubeCL memory stages."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[4] / "docs/performance/burn/profiling/a16-gradient-roots"
sys.path.insert(0, str(HERE.parent / "workspace"))
from export import PHASES, counters, gap, publish
from perf import worker_pairs
from study import ROOT, STANDARD, digest

sys.path.insert(0, str(ROOT / "crates/bench/compare/cubecl/live-adam"))
import control_evidence
import control_table
from archive import check, trace_row

TASKS = ("lake", "cliff", "inventory")
BASE = STANDARD | {"engine": "gradient", "group_steps": 35}
SINGLE = BASE | {
    "steps": 12,
    "group_steps": 3,
    "batch": 1,
    "hidden": 33,
    "seed": 9113,
    "sync": 4,
}
LARGE = BASE | {
    "method": "dqn",
    "steps": 32,
    "group_steps": 8,
    "batch": 128,
    "hidden": 127,
    "seed": 9109,
    "sync": 7,
}
CASES = {
    "main": (BASE, TASKS, 10, 71307),
    "edge-1": (BASE | {"sync": 1}, ("lake",), 8, 71307),
    "edge-36": (BASE | {"sync": 36}, ("lake",), 8, 71307),
    "check-dqn": (LARGE, TASKS[1:], 10, 71309),
}
SIDES = {"off": "reference", "on": "rust"}


def verify_trial(trial, spec, baseline, peer="gradient"):
    check(
        trial,
        spec=spec,
        backend="gpu",
        model_transfer=False,
        reference_build=baseline,
        reference_inference="graph",
        reference_engine=peer,
        build=baseline | {"root_gradient": True},
    )


def semantic(report, baseline):
    control_table.check_report(report)
    control_table.check_measurements(report)
    check(
        report,
        blocks=1,
        warmup=1,
        warmup_ms=0,
        calls_per_block={"train": 3, "infer": 3},
        gates={"timing": False, "policy": False},
    )
    cases = product(TASKS, ("dqn", "double", "returns"))
    for (task, method), trial in zip(cases, report["results"].values(), strict=True):
        verify_trial(trial, SINGLE | {"method": method, "task": task}, baseline, "burn")
        yield {
            "task": task,
            "method": method,
            "train_policy_pairs": len(trial["train"]["policy_disagreement_pairs"]),
            "infer_policy_pairs": len(trial["infer"]["policy_disagreement_pairs"]),
            "infer_max_abs_q": trial["infer"]["gap"]["max_abs_q"],
            **trial["train"]["gap"],
            **{"max_abs_" + k: v for k, v in trial["weight_gap"].items()},
        }


def traces(read, main, lake, linked, *, layout):
    if layout not in ("dense", "packed"):
        raise ValueError("unknown successor layout")
    shared = {k: main[k] for k in ("workers", "accelerator", "machine", "affinity")}
    expected_digest = expected_live = None
    for method, sync in (
        ("double", 8),
        ("double", 36),
        ("double", 1),
        ("dqn", 8),
        ("returns", 8),
    ):
        spec = BASE | {"method": method, "sync": sync}
        identity = linked.get(sync, {}) if method == "double" else {}
        for arm, side in SIDES.items():
            name = f"trace-{method}-{sync}-{arm}"
            x = read(name)
            d = read(name + ".detail")
            check(
                x,
                **shared,
                scope="warm",
                backend="rust",
                operation="train",
                warmup=24,
                repeat=3,
                spec=spec,
                build=lake["build"] | {"root_gradient": arm == "on"},
                program_sha256=main[
                    "program_sha256" if arm == "on" else "reference_sha256"
                ],
                cubecl_environments={"rust": main["cubecl_environments"][side]},
            )
            shared.setdefault("profiler", x["profiler"])
            for k in ("replay_sha256", "workload_sha256"):
                identity.setdefault(k, x[k])
            check(x, **identity)
            expected_digest = expected_digest or d["input_digest"]
            row = trace_row(x, "gradient", arm)
            n = row["fits"]
            steps = spec["steps"]
            live = d["live"]
            valid = (
                not any(live)
                if method == "returns"
                else all(0 < v < spec["batch"] for v in live)
            )
            if len(live) != steps or not valid:
                raise ValueError("expected mixed Q batches and closed returns")
            roots = list(range(steps)) if arm == "on" and method != "returns" else []
            if method != "returns":
                expected_live = expected_live or live
                check(d, live=expected_live)
            padded = sum(spec["batch"] - live[i] for i in roots)
            check(
                d,
                input_digest=expected_digest,
                root_steps=roots,
                padded_rows=padded,
                kernel_streams=1,
                main_products=row["a16_gemm"],
                matched_products=row["a16_gemm"],
            )
            count = Counter(d["count"])
            graph = sum(v for k, v in count.items() if k.startswith("graph_"))
            # These profiles cover one group. Only copies after the initial update prove the two Double DQN projections agree at that step.
            reused = list(range(sync, steps, sync)) if method == "double" else []
            forwards = int(method != "returns") + int(method == "double")
            moved = 2 * n * (len(roots) * forwards - len(reused)) if roots else 0
            # The supervised graph has two forward and three backward products.
            expected = n * (5 * steps + 2 * forwards * len(roots))
            outside = 0 if roots else 2 * n * (steps * forwards - len(reused))
            check(
                count,
                graph_gemm=expected,
                outside_gemm=outside,
                graph_first=n * len(roots),
                outside_first=n * (steps * int(method != "returns") - len(roots)),
                outside_step=4 * n * steps,
                outside_refresh=n * (steps + len(roots)),
                graph_guard=n * steps,
            )
            check(
                row,
                kernels=sum(count.values()),
                graph_kernels=graph,
                graph_launches=n * steps,
                kernels_ms=sum(d["ns"].values()) / 1e6,
                launches=sum(count.values()) - graph + row["graph_launches"],
                a16_gemm=expected + outside,
                dtoh_bytes=n * steps * 4,
                dtoh_calls=n * steps,
            )
            check(
                x["payload"],
                required_bytes={"htod": 0, "dtoh": n * steps * 4},
                extra_bytes={"htod": 0, "dtoh": 0},
            )
            if sum(d["consecutive"].values()) != row["kernels"] - 1:
                raise ValueError("expected serial kernels on one stream")
            if set(x["transfers"]) != {"dtoh"}:
                raise ValueError("unexpected copies")
            kernels = x["kernel_breakdown"]
            selects = sum(
                v["calls"] for k, v in kernels.items() if k.startswith("select_kernel_")
            )
            expected_select = n * len(roots) * 2 if layout == "dense" else 0
            # Both builds have one other outside kernel per trace.
            check(count, outside_other=1 + expected_select)
            if selects != expected_select:
                raise ValueError("unexpected successor materialization")
            yield {
                "method": method,
                "sync": sync,
                **row,
                "input_sha256": expected_digest,
                "live_rows_per_fit": sum(live),
                "refresh_ns": d["ns"]["outside_refresh"],
                **{f"gap_{k}_ns": v for k, v in sorted(d["consecutive_ns"].items())},
                "outside_products": outside,
                "graph_products": expected,
                "roots": count["graph_first"],
                "refresh": count["outside_refresh"],
                "select": selects,
                "global": kernels.get("globalKernel", {}).get("calls", 0),
                "moved_products": moved,
                "padding_rows": n * forwards * padded,
                "repeated_selector_rows": n * sum(live[i] for i in reused)
                if roots
                else 0,
                "repeated_products": n * len(reused) * 2 if roots else 0,
            }


def memory(read):
    baseline = None
    for arm in SIDES:
        m = read("memory-" + arm)
        check(m, spec=BASE)
        samples = m["samples"]
        free = samples[0]["device_free_bytes"]
        if [s["phase"] for s in samples] != PHASES or len(
            {s["device_total_bytes"] for s in samples}
        ) != 1:
            raise ValueError("memory phases or capacity changed")
        baseline = baseline or m["weights"]
        delta = {
            f"max_abs_{k}": gap(baseline[k], m["weights"][k])
            for k in ("online", "target")
        }
        for s in samples:
            yield {
                "side": arm,
                "phase": s["phase"],
                **counters(s, free),
                **{
                    k: v if s["phase"] == "verified" else None for k, v in delta.items()
                },
            }


def tables(folder, layout):
    outputs = {k + ".csv": [] for k in ("timing", "evidence", "pairs", "inputs")}

    def read(name):
        path = folder / (name + ".json")
        outputs["inputs.csv"].append({"report": path.name, "sha256": digest(path)})
        return json.loads(path.read_bytes())

    main = read("main")
    lake = next(iter(main["results"].values()))
    baseline = lake["reference_build"]
    check(
        baseline,
        root_gradient=False,
        eager_cuda=True,
        debug_assertions=False,
        reuse_synced_scores=True,
    )
    # The driver isolates CubeCL tuning by executable. Candidate environment names must change along with the build in the second comparison.
    check(
        main["cubecl_environments"],
        rust="q-control-" + main["program_sha256"][:16],
        reference="q-control-" + main["reference_sha256"][:16],
    )
    if main["program_sha256"] == main["reference_sha256"]:
        raise ValueError("need two different executables")
    common = {
        k: main[k]
        for k in (
            "program_sha256",
            "reference_sha256",
            "machine",
            "affinity",
            "accelerator",
            "cubecl_environments",
        )
    }
    common.update(
        peer="reference",
        workers=2,
        isolated_workers=True,
        check_trace=True,
        check_repeats=True,
    )
    linked = {}
    for name, (spec, tasks, blocks, seed) in CASES.items():
        path = folder / (name + ".json")
        report = main if name == "main" else read(name)
        check(
            report,
            **common,
            timing_scope="fresh_pairs",
            blocks=blocks,
            warmup=3,
            warmup_ms=500,
            first_operation="train",
            precondition_with_training=True,
            max_clock_spread=0.05,
            order_seed=seed,
            gates={"timing": True, "policy": False},
            calls_per_block={"train": 51, "infer": 101},
        )
        outputs["timing.csv"].extend(control_table.rows(path, "gradient-roots"))
        outputs["evidence.csv"].extend(control_evidence.rows(path, 0.05))
        for task, trial in zip(tasks, report["results"].values(), strict=True):
            verify_trial(trial, spec | {"task": task}, baseline)
            if task == "lake":
                linked[spec["sync"]] = {
                    k: trial[k] for k in ("replay_sha256", "workload_sha256")
                }
            key = {"trial": name, "task": task}
            outputs["pairs.csv"].extend(worker_pairs(report, trial, key, ("on", "off")))
    reference = read("semantic")
    check(reference, **common)
    outputs["semantic.csv"] = list(semantic(reference, baseline))
    outputs["traces.csv"] = list(traces(read, main, lake, linked, layout=layout))
    outputs["memory.csv"] = list(memory(read))
    return outputs, main


def both(dense, packed):
    outputs = defaultdict(list)
    reference = None
    ids = set()
    for layout, path in (("dense", dense), ("packed", packed)):
        part, report = tables(path, layout)
        reference = reference or {
            key: report[key]
            for key in (
                "reference_sha256",
                "machine",
                "affinity",
                "accelerator",
            )
        }
        check(report, **reference)
        ids.add(report["program_sha256"])
        outputs["programs.csv"].append(
            {
                "layout": layout,
                "candidate_sha256": report["program_sha256"],
                "reference_sha256": report["reference_sha256"],
            }
        )
        for key, rows in part.items():
            outputs[key].extend({"layout": layout, **row} for row in rows)
    if len(ids) != 2 or len({x["input_sha256"] for x in outputs["traces.csv"]}) != 1:
        raise ValueError(
            "need two distinct candidate programs with the same profile inputs"
        )
    return outputs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dense", type=Path)
    cli.add_argument("packed", type=Path)
    cli.add_argument("--write", type=Path, help="new output directory for a fresh run")
    args = cli.parse_args()
    if args.write and args.write.exists():
        cli.error("choose a new output directory")
    publish(both(args.dense, args.packed), bool(args.write), args.write or DOCS)
