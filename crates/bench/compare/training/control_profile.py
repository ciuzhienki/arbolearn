"""Profile an isolated CUDA training or inference range after warmup.

Use control.py for latency tests. Host API calls can overlap GPU work.
Keep those times separate.
"""

import argparse
import ctypes.util
import json
import subprocess
import sys
from pathlib import Path

from control_config import (
    JAX_WORKER,
    METHODS,
    TASKS,
    binary_id,
    call,
    check_cpu_dispatch,
    check_programs,
    check_spec,
    configure,
    execution_options,
    jax_options,
    process,
    profile_environment,
    read,
    replay_metadata,
    require_host_result,
    settings,
    validate_execution,
)
from control_profile_checks import (
    check_dispatch,
    check_gemm,
    check_graphs,
    gemm_option,
    jax_successor_rows,
    live_batches,
    passes,
    payload,
    product_matcher,
    trace_header,
)
from control_profile_trace import (
    API_GROUPS,
    allocation_events,
    clock_samples,
    coverage,
    distribution,
    heap_header,
    heap_snapshot,
    kernel_clocks,
    kernel_events,
    summarize_trace,
)
from control_profiling import nsys_command

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _isolated import accelerator

# Keep the shared product reader and existing control_profile imports working.
__all__ = [
    "API_GROUPS",
    "allocation_events",
    "begin_worker",
    "capture",
    "check_dispatch",
    "check_gemm",
    "clock_samples",
    "compilations",
    "counters",
    "coverage",
    "distribution",
    "gemm_option",
    "heap_header",
    "heap_snapshot",
    "jax_successor_rows",
    "kernel_clocks",
    "kernel_events",
    "live_batches",
    "main",
    "options",
    "passes",
    "payload",
    "product_matcher",
    "summarize_trace",
    "trace_header",
]


def begin_worker(args, w, spec, problem):
    """Verify the worker that runs the experiment, including a JAX peer."""
    header = require_host_result(read(w)) if problem is None else call(w, problem)
    if header["backend"] != ("cpu" if args.cpu else "gpu"):
        raise ValueError("unexpected worker backend")
    replay = problem or header
    metadata = replay_metadata(replay, spec)
    if "build" in replay:
        metadata["build"] = replay["build"]
    if args.jax:
        metadata["jax_cpu_async"] = check_cpu_dispatch(args, header)
        if "jax" in header:
            metadata["jax_version"] = header["jax"]
    return metadata


def compilations(args, execution, spec, program, problem):
    """Count backend compile records at synchronized request boundaries.

    CubeCL debug logging enables kernel profiling, which breaks graph capture.
    Keep these measurements separate from timing gates.
    """
    env = profile_environment(execution)
    if args.jax:
        env["JAX_LOG_COMPILES"] = "1"
        marker = b"Finished XLA compilation"
    else:
        env["CUBECL_DEBUG_LOG"] = "stderr"
        marker = b"[START_KERNEL_COMPILATION]"
    path = Path(str(args.output) + ".log")
    counts = {}
    with path.open("xb") as log, path.open("rb") as events:
        tail = b""

        def snapshot(stage):
            # Count each marker when its last byte arrives, even across requests.
            nonlocal tail
            counts[stage] = 0
            while chunk := events.read(65536):
                data = tail + chunk
                counts[stage] += data.count(marker)
                tail = data[1 - len(marker) :]

        with process(program, env=env, stderr=log) as w:
            metadata = begin_worker(args, w, spec, problem)
            snapshot("setup")
            for stage, request in (
                ("infer", {"infer": 1}),
                ("first_fit", {"train": 1}),
                ("warmup", {"train": args.warmup}),
                ("repeat", {"train": args.repeat}),
            ):
                call(w, request)
                snapshot(stage)
        snapshot("shutdown")
    if not sum(counts.values()):
        raise ValueError("no compiler records found, check log format and backend")
    return dict(
        execution | metadata,
        device="cpu" if args.cpu else "gpu",
        backend="jax" if args.jax else "rust",
        compiler_events=counts,
        warmup=args.warmup,
        repeat=args.repeat,
    )


def counters(args, execution, spec, program, problem):
    """Separate process. Only start host sampling after synchronized warmup."""
    env = profile_environment(execution)
    prefix = args.output.resolve()
    if args.heap or args.cpu_samples:
        name = "tcmalloc" if args.heap else "profiler"
        library = ctypes.util.find_library(name)
        if not library or not sys.platform.startswith("linux"):
            raise RuntimeError(f"profiling needs Linux and gperftools lib{name}")
        # Never auto-start the profiler during worker initialization.
        for key in (
            "HEAPPROFILE",
            "HEAPPROFILESIGNAL",
            "CPUPROFILE",
            "CPUPROFILESIGNAL",
        ):
            env.pop(key, None)
        env.update(
            LD_PRELOAD=library,
            MCTS_BENCH_PROFILE=str(prefix) + (".prof" if args.cpu_samples else ""),
            MCTS_BENCH_HEAP_BLOCK=str(args.repeat if args.heap else 0),
            HEAP_PROFILE_ALLOCATION_INTERVAL="0",
            HEAP_PROFILE_INUSE_INTERVAL="0",
            HEAP_PROFILE_TIME_INTERVAL="0",
            CPUPROFILE_FREQUENCY=str(args.frequency),
        )
        if args.heap and any(prefix.parent.glob(prefix.name + ".*.heap")):
            raise FileExistsError(f"existing heap profile for {prefix}")
        if args.cpu_samples and Path(env["MCTS_BENCH_PROFILE"]).exists():
            raise FileExistsError(env["MCTS_BENCH_PROFILE"])
    metadata = dict(
        device="cpu" if args.cpu else "gpu",
        **execution,
        backend="jax" if args.jax else "rust",
        operation=args.operation,
        warmup=args.warmup,
        repeat=args.repeat,
    )
    samples = []
    with (
        Path(str(prefix) + ".log").open("x", encoding="utf-8") as log,
        process(program, env=env, stderr=log) as w,
    ):
        metadata.update(begin_worker(args, w, spec, problem))
        call(w, {args.operation: args.warmup})
        if args.cpu_samples:
            call(w, {"profile_" + args.operation: args.repeat})
            path = Path(env["MCTS_BENCH_PROFILE"])
            if path.stat().st_size == 0:
                raise RuntimeError("empty CPU profile")
            return dict(**metadata, frequency=args.frequency, profile=path.name)
        if args.heap:
            before = call(w, "memory")
            call(w, {"profile_" + args.operation: args.repeat * args.memory_blocks})
            after = call(w, "memory")
            metadata["pool"] = {
                "before": before["allocator"],
                "after": after["allocator"],
            }
        for i in range(args.memory_blocks + 1):
            if args.heap:
                row = {"host": heap_snapshot(prefix, i + 1)}
            else:
                if i:
                    call(w, {args.operation: args.repeat})
                row = call(w, "memory")
            row["calls"] = args.warmup + i * args.repeat
            samples.append(row)
    return dict(**metadata, samples=samples)


def capture(args):
    execution = configure(args, cuda=not args.cpu)
    result = _capture(args, execution)
    check_programs(execution, args)
    return result


def _capture(args, execution):
    spec = settings(args, args.task, args.method, args.seed)
    program = [args.program.resolve(), json.dumps(spec), "--serve"]
    # A process trace includes setup and reporting. Avoid nested profiler ranges.
    prefix = "" if args.startup else "profile_"
    requests = [{prefix + args.operation: args.repeat}]
    if args.warmup:
        requests.insert(0, {args.operation: args.warmup})
    env = profile_environment(execution)
    problem = None
    if args.jax:
        setup = subprocess.run(
            program, input="", text=True, capture_output=True, check=True, env=env
        )
        options = jax_options(args)
        execution.update(options)
        problem = require_host_result(json.loads(setup.stdout)) | options
        check_spec(problem, spec)
        if args.operation == "train":
            execution["jax_successor_rows"] = jax_successor_rows(problem)
        requests.insert(0, problem)
        program = [sys.executable, JAX_WORKER]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.hlo:
        path = Path(str(args.output) + ".hlo")
        with process(program, env=env) as worker:
            metadata = begin_worker(args, worker, spec, problem)
            text = call(worker, "hlo")["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("JAX returned no optimized HLO")
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
        return dict(
            execution | metadata,
            backend="jax",
            scope="optimized_hlo",
            hlo_sha256=binary_id(path),
        )
    if args.compilations:
        return compilations(args, execution, spec, program, problem)
    if args.memory or args.heap or args.cpu_samples:
        return counters(args, execution, spec, program, problem)
    command = nsys_command(
        args.output, program, whole_graph=args.whole_graph, startup=args.startup
    )
    with (
        Path(str(args.output) + ".log").open("x", encoding="utf-8") as log,
        clock_samples(args.sample_clocks) as samples,
    ):
        subprocess.run(
            command,
            input="".join(json.dumps(v) + "\n" for v in requests),
            text=True,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
    result = summarize_trace(
        Path(str(args.output) + ".sqlite"), samples, whole_graph=args.whole_graph
    )
    measured = trace_header(Path(str(args.output) + ".log"), jax=args.jax)
    header = problem or measured
    if args.whole_graph:
        check_graphs(result, header, args.repeat, args.operation)
    if header["backend"] != "gpu" or measured["backend"] != "gpu":
        raise ValueError("a CUDA trace needs GPU replay and worker backends")
    if args.jax:
        check_cpu_dispatch(args, measured)
        result["jax_version"] = measured["jax"]
    result["payload"] = payload(
        result, header, args.operation, args.repeat, cold=args.cold or args.startup
    )
    result["scope"] = "process" if args.startup else ("first" if args.cold else "warm")
    result["build"] = header["build"]
    if not args.whole_graph and result["scope"] == "warm" and not args.jax:
        result["checked_kernels"] = check_dispatch(
            result, header, args.repeat, args.operation
        )
    if args.gemm_symbol is not None:
        result["checked_products"] = check_gemm(
            result, header, args.repeat, args.operation, args.gemm_symbol
        )
    # Collect provenance outside the captured interval. Keep machine,
    # user and GPU serial numbers out of the report.
    result.update(
        **execution,
        accelerator=accelerator(0),
        profiler=subprocess.check_output(["nsys", "--version"], text=True).strip(),
        operation=args.operation,
        **replay_metadata(header, spec),
        backend="jax" if args.jax else "rust",
        repeat=args.repeat,
        warmup=args.warmup,
    )
    return result


def options(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--sqlite", type=Path, help="summarize an existing isolated training range"
    )
    source.add_argument("--program", type=Path, help="q_control built with cuda-fast")
    cli.add_argument(
        "--output",
        type=Path,
        help="fresh path prefix for the Nsight report, SQLite and log",
    )
    cli.add_argument("--jax", action="store_true")
    cli.add_argument(
        "--cpu",
        action="store_true",
        help="profile CPU allocations, host stacks or JAX compilation",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--memory",
        action="store_true",
        help="sample allocator usage after warmup and repeated calls",
    )
    mode.add_argument(
        "--heap",
        action="store_true",
        help="also count host allocations with gperftools in a separate worker",
    )
    mode.add_argument(
        "--cpu-samples",
        action="store_true",
        help="sample host CPU stacks with gperftools during a batch of warmed calls",
    )
    cli.add_argument("--frequency", type=int, default=750)
    cli.add_argument("--memory-blocks", type=int, default=4)
    mode.add_argument(
        "--cold",
        action="store_true",
        help="trace the first call after setup, including lazy compilation",
    )
    mode.add_argument(
        "--startup",
        action="store_true",
        help="profile worker initialization through one operation, reporting and exit",
    )
    mode.add_argument(
        "--compilations",
        action="store_true",
        help="count compiler log events in a separate worker instead of collecting a timing trace",
    )
    mode.add_argument(
        "--hlo",
        action="store_true",
        help="save the optimized JAX training module to OUTPUT.hlo without timing",
    )
    cli.add_argument("--task", choices=TASKS, default="lake")
    cli.add_argument("--operation", choices=("train", "infer"), default="train")
    cli.add_argument("--method", choices=METHODS, default="double")
    cli.add_argument("--seed", type=int, default=41)
    cli.add_argument(
        "--sample-clocks",
        action="store_true",
        help="sample the SM clock inside the Nsight kernel range when NVML identifies one GPU",
    )
    cli.add_argument(
        "--whole-graph",
        action="store_true",
        help="measure a warm, resident Burn graph as one interval without tracing its nodes",
    )
    gemm_option(cli)
    execution_options(cli, profile=True)
    args = cli.parse_args(argv)
    if args.defer_losses and not args.program:
        cli.error("--defer-losses needs a fresh --program run")
    if args.hlo and (
        not args.program
        or not args.jax
        or args.operation != "train"
        or args.boundary != "fit"
        or (args.engine == "schedule" and not args.cpu)
    ):
        cli.error("--hlo needs a resident --program --jax training fit")
    host_stats = args.heap or args.cpu_samples
    compiler = args.compilations or args.hlo
    nsight = args.program and not (args.cpu or compiler or args.memory or host_stats)
    warm_burn = nsight and not (args.jax or args.cold or args.startup)
    if args.gemm_symbol is not None:
        if not warm_burn or args.whole_graph:
            cli.error("--gemm-symbol needs a warm Burn node trace")
        try:
            product_matcher(args.gemm_symbol)
        except ValueError as error:
            cli.error(str(error))
    if args.sample_clocks and not nsight:
        cli.error("--sample-clocks needs a fresh Nsight capture")
    if args.program:
        if args.whole_graph:
            selected = args.engine if args.operation == "train" else args.inference
            if selected not in ("graph", "rolling") or not warm_burn:
                cli.error("--whole-graph requires a warm resident Burn graph capture")
        if args.output is None:
            cli.error("capture needs --output")
        validate_execution(cli, args, not args.cpu, [args.seed])
        if args.cpu and not (host_stats or (args.jax and compiler)):
            cli.error(
                "--cpu needs a host profiler or --jax with --compilations or --hlo"
            )
        if not (1 <= args.frequency <= 4000):
            cli.error("frequency must be in 1..4000 Hz")
        if args.memory_blocks < 1:
            cli.error("--memory-blocks must be positive")
        if args.compilations and args.operation != "train":
            cli.error("--compilations always records both prediction and training")
        if (
            args.compilations
            and not args.jax
            and (args.engine != "burn" or args.inference.startswith("graph"))
        ):
            cli.error("compiler logging requires a separate ordinary Burn or JAX run")
        if args.cold or args.startup:
            args.warmup = 0
            args.repeat = 1
    return args


def main(argv=None):
    args = options(argv)
    report = (
        summarize_trace(args.sqlite, whole_graph=args.whole_graph)
        if args.sqlite
        else capture(args)
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
