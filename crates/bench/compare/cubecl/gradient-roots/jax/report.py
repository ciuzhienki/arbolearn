"""Audit grouped Rust training against the independent JAX worker."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tables import BASE, DOCS, LARGE, ROOT, TASKS, check, digest, publish

sys.path.insert(0, str(ROOT / "crates/bench/compare/training"))
import control_evidence
import control_table
from control_config import workload_spec
from perf import evidence, worker_pairs
from queue_traces import row as profile_row

PANELS = [
    "main-packed",
    "main-off",
    "dqn-off",
    "dqn-packed",
    "rolling-main-packed",
    "rolling-dqn-packed",
    "static-lake-packed",
    "step-lake-packed",
    "rolling-unroll-packed",
    "rolling-static-packed",
]


def settings(panel):
    if panel.startswith("rolling-"):
        label = {"rolling-static": "main", "rolling-unroll": "dqn"}.get(
            panel, panel.removeprefix("rolling-")
        )
        spec, tasks, seed = settings(label)
        return spec | {"engine": "rolling"}, tasks[:1], seed
    if panel == "dqn":
        return LARGE, TASKS[1:], 71309
    if panel == "main":
        return BASE, TASKS, 71307
    kind, task = panel.split("-")
    if kind not in ("step", "static") or task not in TASKS:
        raise ValueError(f"unknown panel {panel}")
    spec = dict(BASE, boundary="step" if kind == "step" else "fit")
    del spec["group_steps"]
    return spec, (task,), 71307


def read(folder, name, out):
    path = folder / (name + ".json")
    out["inputs.csv"].append({"report": path.name, "sha256": digest(path)})
    return json.loads(path.read_bytes())


def scheduling(diag):
    # A scheduler slice alone cannot establish contention or a change of CPU.
    (threads,) = diag["blocks"]["rust"]
    (peer,) = diag["blocks"]["jax"]
    service = [t for t in threads if t["thread"].startswith("DSD-")]
    submit = [t for t in threads if t["thread"].startswith("q-")]
    if not submit or not service:
        raise ValueError("missing Rust issuing or service thread")
    return {
        "train_service_slices": sum(t["slices"] for t in service),
        "train_service_cpu_ms": sum(t["cpu_ms"] for t in service),
        "train_issuer_slices": sum(t["slices"] for t in submit),
        "train_issuer_cpu_ms": sum(t["cpu_ms"] for t in submit),
        "train_rust_runnable_ms": sum(t["runnable_ms"] for t in threads),
        "train_rust_wall_ns": diag["controller"]["rust"][0]["wall_ns"],
        "train_peer_cpu_ms": sum(t["cpu_ms"] for t in peer),
        "train_peer_slices": sum(t["slices"] for t in peer),
        "train_peer_runnable_ms": sum(t["runnable_ms"] for t in peer),
        "train_peer_wall_ns": diag["controller"]["jax"][0]["wall_ns"],
    }


def timings(folder, names, out):
    common = {}
    programs = {}
    baseline = {}
    workloads = {}
    images = {}
    records = {}
    for name in names:
        panel, arm = name.rsplit("-", 1)
        spec, tasks, seed = settings(panel)
        report = read(folder, name, out)
        path = folder / (name + ".json")
        if arm not in ("off", "packed"):
            raise ValueError("unknown Rust worker")
        common = common or {
            k: report[k]
            for k in ("machine", "affinity", "accelerator", "jax_worker_sha256")
        }
        programs.setdefault(arm, report["program_sha256"])
        check(
            report,
            **common,
            program_sha256=programs[arm],
            peer="jax",
            workers=2,
            blocks=10,
            order_seed=seed,
            first_operation="train",
            diagnostics_enabled=True,
            precondition_with_training=True,
            warmup=3,
            warmup_ms=500,
            warmup_source="self",
            calls_per_block={"train": 51, "infer": 101},
            max_clock_spread=0.05,
            timing_scope="fresh_pairs",
            pair_unit="process",
            check_trace=True,
            check_repeats=True,
            isolated_workers=True,
            gates={"timing": True, "policy": False},
            cubecl_environments={"rust": "q-control-" + programs[arm][:16]},
        )
        for row in control_table.rows(path, "gradient-roots-jax"):
            check(row, clocks_matched=report["blocks"], clocks_missing=0)
            out["timing.csv"].append(row)
        out["evidence.csv"].extend(control_evidence.rows(path, 0.05))
        for task, trial in zip(tasks, report["results"].values(), strict=True):
            baseline = baseline or trial["build"] | {"root_gradient": False}
            check(
                baseline,
                eager_cuda=True,
                debug_assertions=False,
                checked_gradients=True,
                fusion=False,
                cube_root=True,
                cube_adam=True,
                grouped_adam=True,
                profile_graph=True,
                profile_rolling=True,
                autotune=False,
                resident=True,
            )
            static = panel.startswith("static-") or panel == "rolling-static"
            check(
                trial,
                backend="gpu",
                spec=spec | {"task": task},
                build=baseline | {"root_gradient": arm == "packed"},
                model_transfer=False,
                jax_powi=True,
                jax_static=static,
                jax_compact=static,
                jax_unroll=8 if panel == "rolling-unroll" else 1,
            )
            if trial.get("jax_controls", False) != (
                "group_steps" in spec and not static
            ):
                raise ValueError("JAX control schedule changed")
            identity = json.dumps(workload_spec(trial["spec"]), sort_keys=True)
            check(
                trial,
                workload_sha256=workloads.setdefault(
                    identity, trial["workload_sha256"]
                ),
            )
            # Compare library names only.
            for start in trial["starts"]:
                for side in ("rust", "jax"):
                    libs = start["cuda_libs"][side]
                    for lib in ("cuda", "cublas", "cublasLt"):
                        if (
                            not libs[lib]
                            or images.setdefault(lib, libs[lib]) != libs[lib]
                        ):
                            raise ValueError(f"missing or inconsistent {lib} images")
            records[panel, arm, task] = (report, trial)
            key = {"report": name, "task": task}
            pairs = worker_pairs(report, trial, key, ("rust", "peer"))
            for pair, train, diag in zip(
                pairs,
                trial["train"]["diagnostics"],
                trial["infer"]["diagnostics"],
                strict=True,
            ):
                pair.update(scheduling(train))
                usage = diag["after"]["jax"]["allocator"]
                if usage:
                    pair.update(
                        peer_live_bytes=usage.get("bytes_in_use"),
                        peer_reserved_bytes=usage.get("pool_bytes"),
                    )
            out["pairs.csv"].extend(pairs)
            out["quality.csv"].append(
                evidence(report, trial, key, pairs, "rust")
                | {
                    "jax": trial["jax"],
                    "replay_sha256": trial["replay_sha256"],
                    "rust_loss_repeat_delta": trial["train"]["rust"][
                        "max_loss_repeat_delta"
                    ],
                    "peer_loss_repeat_delta": trial["train"]["jax"][
                        "max_loss_repeat_delta"
                    ],
                }
            )
    if len(set(programs.values())) != len(programs):
        raise ValueError("expected distinct Rust binaries")
    if common["jax_worker_sha256"] != digest(
        ROOT / "crates/bench/compare/training/control_jax.py"
    ):
        raise ValueError("JAX worker differs from the source tree")
    if len({trial["jax"] for _, trial in records.values()}) != 1:
        raise ValueError("JAX version changed")
    return records


def profile(data, trial, key):
    n = data["repeat"]
    spec = trial["spec"]
    steps = spec["steps"]
    groups = steps // spec["group_steps"]
    check(data, scope="warm", repeat=3, warmup=24)
    check(data["payload"], required_bytes={"htod": 0, "dtoh": steps * n * 4})
    if data["payload"]["extra_bytes"] != {"htod": 0, "dtoh": 0}:
        raise ValueError("unexpected host traffic")
    jax = key["side"] == "jax"
    dtoh = data["transfers"]["dtoh"]
    rolling = spec["engine"] == "rolling"
    if data["transfers"].keys() - {"dtoh", "memset", "dtod"}:
        raise ValueError("only loss downloads expected")
    check(dtoh, calls=n * (groups if jax or rolling else steps), bytes=steps * n * 4)
    kernels = data["kernel_breakdown"]

    def count(prefix):
        return sum(v["calls"] for k, v in kernels.items() if k.startswith(prefix))

    check(data["kernels"], calls=count(""))
    for prefix, expected in data.get("checked_kernels", {}).items():
        if count(prefix) != expected:
            raise ValueError(f"unexpected {prefix} count")
    if not jax:
        check(
            data["checked_kernels"],
            guard_=steps * n,
            step_kernel_=(1 if rolling else 4) * steps * n,
            step_kernel_group_=steps * n if rolling else 0,
        )
        check(data["api"]["cuGraphLaunch"], calls=n * (groups if rolling else steps))
    else:
        rows = data["jax_successor_rows"]
        live = rows["live_by_step"]
        if len(live) != steps or any(not 0 <= m <= spec["batch"] for m in live):
            raise ValueError("invalid live successor counts")
        inputs = live if trial["jax_compact"] else [spec["batch"]] * steps
        check(
            rows,
            input_per_fit=sum(inputs),
            input_by_step=inputs,
            live_per_fit=sum(live),
            padding_per_fit=sum(inputs) - sum(live),
        )
    sync = data["synchronization"]
    graph = data["api"].get("cuGraphLaunch", {})
    updates = data["api"].get("cuGraphExecNodeSetParams", {})
    return (
        key
        | profile_row(key["side"], data)
        | {
            # JAX takes the Rust worker's replay. Its program is Python.
            "program": data["jax_worker_sha256" if jax else "program_sha256"][:12],
            "replay_worker": data["program_sha256"][:12],
            "dtoh_calls": dtoh["calls"],
            "dtoh_ns": dtoh["ns"],
            **{
                kind + "_" + field: data["transfers"].get(kind, {}).get(field, 0)
                for kind in ("dtod", "memset")
                for field in ("calls", "bytes", "ns")
            },
            "adam_kernels": None if jax else data["checked_kernels"]["step_kernel_"],
            "refresh_kernels": None
            if jax
            else data["checked_kernels"]["refresh_kernel_"],
            "live_rows": data.get("jax_successor_rows", {}).get("live_per_fit"),
            "input_rows": data.get("jax_successor_rows", {}).get("input_per_fit"),
            "graph_launches": graph.get("calls", 0),
            "graph_launch_ms": graph.get("total_ms", 0),
            "graph_updates": updates.get("calls", 0),
            "graph_update_ms": updates.get("total_ms", 0),
            "graph_kernels": data["graph_nodes"]["kernel"]["calls"],
            "idle_ms": data["gpu_idle"]["total_ms"],
            "host_gaps_ms": data["host_api_gaps"]["total_ms"],
            "kernels_ms": data["kernels"]["total_ms"],
            "synchronization": json.dumps(
                {name: v["calls"] for name, v in sync.items()}, sort_keys=True
            ),
            "device_bytes": data["driver_memory"]["device"]["peak_bytes"],
            "pinned_bytes": data["driver_memory"]["pinned"]["peak_bytes"],
            "driver_complete": all(
                v["complete"] for v in data["driver_memory"].values()
            ),
        }
    )


def profiles(
    folder,
    records,
    out,
    panels=(
        "main",
        "dqn",
        "rolling-main",
        "rolling-dqn",
        "rolling-unroll",
        "rolling-static",
    ),
):
    profiler = None
    for panel in panels:
        task = settings(panel)[1][0]
        rolling = panel.startswith("rolling-")
        for side in ("packed", "jax") if rolling else ("off", "packed", "jax"):
            jax = side == "jax"
            report, trial = records[panel, "packed" if jax else side, task]
            common = {
                k: report[k]
                for k in (
                    "machine",
                    "affinity",
                    "workers",
                    "program_sha256",
                    "cubecl_environments",
                )
            }
            common.update(
                {
                    k: trial[k]
                    for k in ("workload_sha256", "replay_sha256", "spec", "build")
                }
            )
            if jax:
                common.update(
                    jax_worker_sha256=report["jax_worker_sha256"],
                    jax_version=trial["jax"],
                    jax_static=trial["jax_static"],
                    jax_compact=trial["jax_compact"],
                    jax_powi=trial["jax_powi"],
                    jax_unroll=trial["jax_unroll"],
                )
            key = {"panel": panel, "task": task, "side": side}
            kinds = ("trace", "memory", "compile") if jax else ("trace", "memory")
            for kind in ("trace",) if rolling else kinds:
                data = read(folder, f"{kind}-{panel}-{side}", out)
                check(data, **common, backend="jax" if jax else "rust")
                if jax and data.get("jax_controls", False) != trial.get(
                    "jax_controls", False
                ):
                    raise ValueError("profile controls differ from timing")
                if kind == "compile":
                    check(data, device="gpu", warmup=3, repeat=3)
                    out["compilation.csv"].append(key | data["compiler_events"])
                    continue
                check(data, operation="train")
                if kind == "trace":
                    profiler = profiler or data["profiler"]
                    check(data, accelerator=report["accelerator"], profiler=profiler)
                    out["traces.csv"].append(profile(data, trial, key))
                    continue
                check(data, device="gpu", warmup=4, repeat=17)
                for i, sample in zip(range(4), data["samples"], strict=True):
                    check(sample, calls=4 + 17 * i)
                    usage = sample["allocator"]
                    out["memory.csv"].append(
                        key
                        | {
                            "calls": sample["calls"],
                            "live_bytes": usage[
                                "bytes_in_use" if jax else "live_bytes"
                            ],
                            "pool_bytes": usage[
                                "pool_bytes" if jax else "reserved_bytes"
                            ],
                            "peak_live_bytes": usage.get("peak_bytes_in_use"),
                            "peak_pool_bytes": usage.get("peak_pool_bytes"),
                            "num_allocs": usage.get("num_allocs"),
                            "allocations": usage.get("allocations"),
                        }
                    )


def tables(folder):
    out = defaultdict(list)
    records = timings(folder, PANELS, out)
    profiles(folder, records, out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--write", type=Path, help="new output directory for a fresh run")
    args = cli.parse_args()
    if args.write and args.write.exists():
        cli.error("choose a new output directory")
    publish(tables(args.folder), bool(args.write), args.write or DOCS / "jax")
