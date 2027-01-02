"""Orchestrate control workers, alternate measurements, and evaluate paired runs."""

import json
import math
import os
import sys
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import control_report
from control_config import (
    JAX_WORKER,
    call,
    check_build,
    check_cpu_dispatch,
    check_programs,
    check_spec,
    configure,
    controller_request,
    jax_options,
    pair_order,
    process,
    read,
    replay_metadata,
    require_host_result,
    scheduling,
    settings,
    time_by_thread,
    validate_reference,
)
from control_failure import validate_quality
from control_options import gate_tests, measurement_settings, options
from control_profiling import pinned_core, report_core, worker_memory
from control_results import (
    Repeats,
    check_policy_difference,
    clock_summary,
    compare_results,
    compare_weights,
    maxima,
    policy_margins,
    policy_summary,
    pool,
    ready_times,
    sampling_summary,
    scheduling_summary,
    timing_gate_diagnostics,
    validate,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _isolated import accelerator, cuda_libs, gpu_mib, sm_clock
from _regression.paired import apply_holm, compare_blocks, summarize


def memory(worker, cuda):
    memory = worker_memory(worker, call)
    return memory | {"gpu_resident_mib": gpu_mib(worker.pid) if cuda else None}


def measure_block(
    worker, operation, count, details, controller=None, *, clock=None, condition=None
):
    """Bracket the worker request with clock reads inside both thread scans.

    Both windows include IPC and any post-fit predictions outside the timers.
    Runnable time overlaps across threads. Keep it alongside raw timings.
    """
    request = {operation: count}
    pinned = details is not None and condition is not None and clock is None
    core = pinned_core(worker) if pinned else None
    if details is not None:
        start = scheduling(worker)
    if clock is not None and condition is not None:
        condition["sm_mhz_before"] = clock()
    if controller is None:
        record = call(worker, request)
    else:
        record = controller_request(controller, call, worker, request)
    if clock is not None and condition is not None:
        condition["sm_mhz_after"] = clock()
    if details is not None:
        details.append(time_by_thread(start, scheduling(worker)))
    if core is not None:
        condition["pinned_cpu"] = report_core(core, pinned_core(worker))
    return record


def precondition(worker, problem, operation, target_ms, repeats):
    """Count the worker's extra call times after initial warmup, excluding IPC."""
    remaining = target_ms * 1_000_000
    calls = elapsed = 0
    estimate_ns = repeats.last_ns
    while remaining > 0:
        # Keep the command and response bounded even for very cheap kernels.
        n = min(8192, max(1, math.ceil(remaining / estimate_ns)))
        record = call(worker, {operation: n})
        values = validate(record, problem, operation, n, worker=repeats.worker)
        repeats.observe(record, values)
        duration = sum(record["times_ns"])
        elapsed += duration
        calls += n
        remaining -= duration
        estimate_ns = duration / n
    return {"calls": calls, "ns": elapsed}


def measure(workers, problem, operation, args, *, reverse, training=None):
    times = {name: [] for name in workers}
    # Keep separate repeat checks even when a completed fit warms the device immediately before a short inference block.
    repeats = training if training is not None and operation == "train" else {}
    final = {}
    gaps = []
    order = list(workers)
    threads = {}
    profile = {}
    clock = getattr(args, "clock", None)
    # The common worker supplies only the extra warmup calls. Each measured worker still compiles and warms its own calls.
    provider = None
    if args.warmup_source != "self":
        if len(workers) != 2 or "rust" not in workers:
            raise ValueError("shared warmup requires both workers")
        peer = next(k for k in workers if k != "rust")
        provider = "rust" if args.warmup_source == "rust" else peer
    for i in range(-1, 1 if args.fresh_pairs else args.blocks):
        if i == 0 and args.diagnostics:
            profile["before"] = {name: call(w, "memory") for name, w in workers.items()}
            threads = {name: scheduling(worker) for name, worker in workers.items()}
            for field in ("blocks", "controller"):
                profile[field] = {name: [] for name in workers}
        if i == 0 and (args.diagnostics or args.warmup_ms or clock):
            profile["conditions"] = {name: [] for name in workers}
        repeat = args.infer_repeat if operation == "infer" else args.repeat
        count = args.warmup if i < 0 else repeat
        for name in order[::-1] if bool(i % 2) != reverse else order:
            worker = workers[name]
            stats = profile.get("blocks", {}).get(name)
            host = profile.get("controller", {}).get(name)
            condition = None
            if i >= 0:
                source = provider or name
                condition = precondition(
                    workers[source],
                    problem,
                    "train" if training is not None else operation,
                    args.warmup_ms,
                    training[source] if training is not None else repeats[source],
                )
                if provider is not None:
                    condition["worker"] = provider
                if training is not None:
                    condition["operation"] = "train"
            record = measure_block(
                worker, operation, count, stats, host, clock=clock, condition=condition
            )
            if profile:
                profile["conditions"][name].append(condition)
            q = validate(record, problem, operation, count, worker=name)
            if i < 0:
                repeats[name] = Repeats(
                    record, q, check=args.check_repeats, worker=name
                )
            else:
                times[name].append(record["times_ns"])
                repeats[name].observe(record, q)
                final[name] = record
        if i >= 0 and len(order) == 2:
            gaps.append(
                compare_results(
                    final["rust"],
                    final[order[1]],
                    problem,
                    operation,
                    check_trace=args.check_trace,
                )
            )
    if args.diagnostics:
        # These cover the whole worker interval (including JSON and predictions), not just the per-fit GPU range isolated with Nsight.
        profile["workers"] = {
            name: time_by_thread(threads[name], scheduling(w))
            for name, w in workers.items()
        }
        profile["after"] = {name: call(w, "memory") for name, w in workers.items()}
    spec = problem["spec"]
    units = (
        spec["batch"] * spec["steps"] if operation == "train" else len(problem["live"])
    )
    result = {"unit": "transitions" if operation == "train" else "states"}
    if gaps:
        result["gap"] = maxima(gaps)
    for name in workers:
        result[name] = dict(
            summarize(times[name], units),
            first_ns=repeats[name].first_ns,
            warmup_ns=[repeats[name].warmup_ns],
            losses=final[name]["losses"],
            max_repeat_delta=repeats[name].value_delta,
            max_loss_repeat_delta=repeats[name].loss_delta,
            values=final[name]["values"],
        )
    if profile:
        result["diagnostics"] = profile
    return result


def score(worker, result, peer, problem, operation="train"):
    # The same evaluator scores both peers. Scoring one phase must not change the heap, cache or high-water mark of only one participant before the next phase.
    result["policy_difference"] = call(
        worker,
        {"compare": [result[peer]["values"], result["rust"]["values"]]},
    )
    for name in ("rust", peer):
        quality = call(worker, {"score": result[name]["values"]})
        validate_quality(quality, operation, name)
        result[name]["quality"] = quality
    check_policy_difference(result, peer, operation)
    policy_margins(
        result["policy_difference"],
        problem,
        result[peer]["values"],
        result["rust"]["values"],
    )


def rust_command(program, spec, environment):
    # Keep the command name and JSON layout independent of the build path.
    return process(
        ["q_control", json.dumps(spec, sort_keys=True), "--serve"],
        executable=program.resolve(),
        env=dict(os.environ, CUBECL_ENVIRONMENT=environment) if environment else None,
    )


def observe(workers, problem, args, reverse):
    # Measure the requested first use before another workload can warm up its kernels. Both evaluation and training start at the initial model.
    operations = (
        ("train", "infer") if args.first_operation == "train" else ("infer", "train")
    )
    training = {} if args.precondition_with_training else None
    result = {
        op: measure(workers, problem, op, args, reverse=reverse, training=training)
        for op in operations
    }
    if training is not None:
        for name, repeated in training.items():
            result["train"][name].update(
                max_repeat_delta=repeated.value_delta,
                max_loss_repeat_delta=repeated.loss_delta,
            )
    result["memory"] = {k: memory(w, args.cuda) for k, w in workers.items()}
    if args.cuda and args.diagnostics:
        result["cuda_libs"] = {k: cuda_libs(w.pid) for k, w in workers.items()}
    if args.check_trace or args.policy_gate:
        result["weights"] = {k: call(w, "verify") for k, w in workers.items()}
    return result


def pair_result(args, peer, data, reference, sample):
    if args.reference:
        engine = args.reference_engine or args.engine
        inference = args.reference_inference or args.inference
        validate_reference(data, reference, engine, inference)
        sample.update(
            reference_build=reference["build"],
            reference_engine=engine,
            reference_inference=inference,
        )
    else:
        sample.update(jax=reference["jax"], **jax_options(args))
        sample["jax_cpu_async"] = reference.get("jax_cpu_async")
    sample.update(
        **replay_metadata(data),
        backend=data["backend"],
        build=data["build"],
        host_head=data["host_head"],
        model_transfer=data["model_transfer"],
        setup_ns={"rust": data["setup_ns"], peer: reference["setup_ns"]},
    )
    for op in ("infer", "train"):
        row = sample[op]
        row["paired"] = compare_blocks(row["rust"]["blocks_ns"], row[peer]["blocks_ns"])
        if "gap" not in row:
            # Isolated workers return exactly one post-warmup block each.
            def record(series):
                (times,) = series["blocks_ns"]
                return series | {"times_ns": times}

            row["gap"] = compare_results(
                record(row["rust"]),
                record(row[peer]),
                data["problem"],
                op,
                check_trace=args.check_trace,
            )
    if args.check_trace or args.policy_gate:
        weights = sample.pop("weights")
        sample["weight_gap"] = compare_weights(
            weights["rust"], weights[peer], len(data["weights"]), check=args.check_trace
        )
    return sample


def command(name, spec, args):
    if name == "jax":
        return process([sys.executable, JAX_WORKER])
    environment = getattr(args, "cubecl_environments", {}).get(name)
    if name == "rust":
        return rust_command(args.program, spec, environment)
    return rust_command(
        args.reference,
        spec
        | {
            "engine": args.reference_engine or args.engine,
            "inference": args.reference_inference or args.inference,
        },
        environment,
    )


def header(worker, name, spec, args, replay=None):
    if name == "jax":
        if replay is None:
            raise ValueError("JAX requires an initialized replay")
        result = call(worker, replay | jax_options(args))
        check_cpu_dispatch(args, result)
    else:
        result = require_host_result(read(worker))
        if name == "rust":
            check_spec(result, spec)
            if args.gate and args.json:
                args.gate_replay = result
    check_build(result, "gpu" if args.cuda else "cpu", args.gate and name != "jax")
    if result.get("host_memory") is True:
        worker.host_memory = True
    return result


def run_pair(spec, args, peer, reverse):
    with ExitStack() as stack:
        # Alternate process creation as well as measured block order.
        order = (peer, "rust") if reverse else ("rust", peer)
        active = {k: stack.enter_context(command(k, spec, args)) for k in order}
        data = header(active["rust"], "rust", spec, args)
        reference = header(active[peer], peer, spec, args, data)
        workers = {"rust": active["rust"], peer: active[peer]}
        result = pair_result(
            args,
            peer,
            data,
            reference,
            observe(workers, data["problem"], args, reverse),
        )
        for op in ("infer", "train"):
            score(active["rust"], result[op], peer, data["problem"], op)
        return result


def isolated_pairs(spec, args, peer, order):
    """No worker, allocator, CUDA context, or helper thread outlives its turn."""
    pairs = []
    replay = None
    prepare = getattr(args, "prepare_worker", None)
    for reverse in order:
        records = {}
        sample = {}
        for name in (peer, "rust") if reverse else ("rust", peer):
            with command(name, spec, args) as worker:
                record = header(worker, name, spec, args, replay)
                if name == "rust":
                    if replay is None:
                        replay = record
                    else:
                        validate_reference(replay, record, args.engine, args.inference)
                records[name] = record
                extra = prepare(worker, name) if prepare is not None else None
                part = observe({name: worker}, replay["problem"], args, False)
                if extra:
                    for op in ("train", "infer"):
                        part[op]["diagnostics"].update(extra)
            for key, row in part.items():
                dest = sample.setdefault(key, {})
                for field, value in row.pop("diagnostics", {}).items():
                    dest.setdefault("diagnostics", {}).setdefault(field, {}).update(
                        value
                    )
                dest.update(row)
        pairs.append(pair_result(args, peer, records["rust"], records[peer], sample))

    # Use the identical Rust evaluator for both peers, only after every timed process has exited. This also works with older --serve binaries.
    with command("rust", spec, args) as judge:
        current = header(judge, "rust", spec, args)
        validate_reference(replay, current, args.engine, args.inference)
        for result in pairs:
            for op in ("infer", "train"):
                score(judge, result[op], peer, replay["problem"], op)
    return pairs


def run(spec, args):
    peer = "reference" if args.reference else "jax"
    if not args.fresh_pairs:
        return run_pair(spec, args, peer, False)
    order = pair_order(args.blocks, args.order_seed)
    if args.isolate_workers:
        pairs = isolated_pairs(spec, args, peer, order)
    else:
        pairs = [run_pair(spec, args, peer, reverse) for reverse in order]
    return pool(pairs, peer, order=order, check_repeats=args.check_repeats)


def evaluate(output, args, comparisons):
    # A single worker pair reports within-process variation. Its blocks cannot establish a cross-build regression. Count seeds, never process starts, as independent observations of policy return.
    policy = policy_summary(output["results"].values(), output["peer"])
    output["policy"] = policy
    selected = {}
    if args.gate:
        selected.update(comparisons)
    if args.policy_gate:
        selected.update({f"{name}/return": case for name, case in policy.items()})
    output["gates"] = {"timing": args.gate, "policy": args.policy_gate}
    return apply_holm(selected)


def main(argv=None):
    return execute(options(argv))


def execute(args, *, prepare_worker=None):
    """Allow isolated diagnostics to prepare each worker before warmup."""
    isolated = args.isolate_workers and args.diagnostics
    if prepare_worker is not None and (args.gate or args.policy_gate or not isolated):
        raise ValueError(
            "worker preparation requires isolated diagnostics without gates"
        )
    args.prepare_worker = prepare_worker
    args.read_clocks = args.cuda and (
        args.diagnostics or args.fresh_pairs or args.max_clock_spread is not None
    )
    with control_report.output_file(args), sm_clock(args.read_clocks) as clock:
        args.clock = clock
        return compare(args)


def compare(args):
    output = {
        **configure(args, cuda=args.cuda),
        **measurement_settings(args),
        "accelerator": accelerator(0 if args.cuda else None),
        "results": {},
    }
    peer = "reference" if args.reference else "jax"
    output["peer"] = peer
    args.cubecl_environments = output.get("cubecl_environments", {})
    output["check_trace"] = args.check_trace
    output["check_repeats"] = args.check_repeats
    if args.gate:
        plan = timing_gate_diagnostics(args.blocks, gate_tests(args))
        output["timing_gate_diagnostics"] = plan
        control_report.print_gate_diagnostics(plan)
    comparisons = {}
    mismatched = []
    contended = []
    for task, method, seed in product(args.task, args.method, args.seed):
        key = f"{task}-{method}-{seed}"
        spec = settings(args, task, method, seed)
        trial = control_report.checked_trial(run, spec, args, output)
        trial["ready_ns"] = ready_times(trial, peer, args.first_operation)
        output["results"][key] = trial
        for op in ("infer", "train"):
            case = trial[op]
            comparisons[f"{key}/{op}"] = case
            case["sampling"] = sampling_summary(trial, op, peer)
            if args.diagnostics:
                stats = scheduling_summary(case, peer, args.max_runnable_share)
                case["scheduler"] = stats
                if not stats["valid"]:
                    contended.append(f"{key}/{op}")
            if args.read_clocks:
                clocks = clock_summary(case, peer, args.max_clock_spread or 0.0)
                case["clocks"] = clocks
                if (
                    args.max_clock_spread is not None
                    and clocks["matched"] != clocks["pairs"]
                ):
                    mismatched.append(f"{key}/{op}")
        control_report.print_trial(key, trial, peer, args)
    check_programs(output, args)
    failures = evaluate(output, args, comparisons)
    return control_report.finish(output, args, failures, mismatched, contended)


if __name__ == "__main__":
    sys.exit(main())
