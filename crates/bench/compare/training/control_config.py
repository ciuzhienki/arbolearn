"""Shared execution contract for the timed and instrumented control runs."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import control_groups
import control_profiling

# Keep the helpers used by the control driver and its callers.
group_controls = control_groups.group_controls
ThreadSample = control_profiling.ThreadSample
placement = control_profiling.placement
scheduling = control_profiling.scheduling
time_by_thread = control_profiling.time_by_thread

JAX_WORKER = Path(__file__).with_name("control_jax.py")
JIT_REQUIRED = "JAX comparisons require JIT. Unset JAX_DISABLE_JIT or set it to 0."
ENGINES = ("burn", "schedule", "exclusive", "graph", "rolling", "gradient")
INFERENCE = ("resident", "upload", "reuse", "graph", "graph-upload")
TASKS = ("lake", "cliff", "inventory")
METHODS = ("dqn", "double", "returns")


def resident_input(mode):
    if mode not in INFERENCE:
        raise ValueError("unknown inference mode")
    return mode in ("resident", "graph")


def supports_pause(engine, backend, *, grouped=False):
    if grouped and engine == "rolling":
        return backend == "gpu"
    return engine == "burn" or (engine, backend) in (
        ("gradient", "gpu"),
        ("schedule", "cpu"),
    )


def execution_options(cli, *, profile):
    cli.add_argument("--engine", choices=ENGINES, default="burn")
    cli.add_argument(
        "--jax-cpu-dispatch",
        choices=("auto", "inline", "async"),
        default="auto",
        help="set the CPU worker's jax_cpu_enable_async_dispatch before backend initialization",
    )
    cli.add_argument(
        "--boundary",
        choices=("fit", "step"),
        default="fit",
        help="wait after a fit (default) or each update with burn, gradient or a CPU schedule",
    )
    cli.add_argument(
        "--group-steps",
        type=int,
        help="keep state for --steps updates, waiting after each equal group by default",
    )
    cli.add_argument(
        "--defer-losses",
        action="store_true",
        help="with rolling, submit each group and wait for all losses at the end of the fit",
    )
    cli.add_argument(
        "--jax-compact",
        action=argparse.BooleanOptionalAction,
        help="pack live JAX successors (default for step or static). A scan pads to the largest step",
    )
    cli.add_argument(
        "--jax-static",
        action="store_true",
        help="compile one explicit whole fit with per-step shapes and fixed target refreshes",
    )
    cli.add_argument(
        "--jax-powi",
        action="store_true",
        help="prepare f32 Adam corrections with integer powers, keeping the native JAX power as the default",
    )
    cli.add_argument(
        "--jax-controls",
        action="store_true",
        help="read resident [rate, bias, epsilon, sync] per update with --group-steps and --jax-powi",
    )
    cli.add_argument(
        "--jax-unroll",
        type=int,
        default=1,
        help="JAX scan iterations per loop body, 0 expands the whole fit",
    )
    cli.add_argument(
        "--inference",
        choices=INFERENCE,
        default="resident",
        help="resident and graph use device inputs. upload, reuse and graph-upload transfer fresh inputs on every prediction",
    )
    cli.add_argument(
        "--workers",
        type=int,
        help="logical CPUs for both workers (default 1 on CPU, inherit affinity on GPU)",
    )
    for name, default in (
        ("steps", 12 if profile else 64),
        ("batch", 17),
        ("hidden", 31),
        ("sync", 8),
        ("warmup", 2),
        ("repeat", 2 if profile else 21),
    ):
        cli.add_argument("--" + name, type=int, default=default)


def validate_execution(cli, args, cuda, seeds):
    if (
        min(args.batch, args.steps, args.hidden, args.sync, args.warmup, args.repeat)
        < 1
    ):
        cli.error("counts must be positive")
    if args.sync >= 2**64:
        cli.error("sync outside u64")
    can_pause = supports_pause(args.engine, "gpu" if cuda else "cpu")
    width = getattr(args, "group_steps", None)
    if getattr(args, "defer_losses", False) and args.engine != "rolling":
        cli.error("--defer-losses requires --engine rolling")
    if args.engine == "rolling" and width is None:
        cli.error("rolling requires --group-steps")
    if width is not None:
        if width < 1 or args.steps % width:
            cli.error("--group-steps must be a positive divisor of --steps")
        if (
            not supports_pause(args.engine, "gpu" if cuda else "cpu", grouped=True)
            or args.boundary != "fit"
        ):
            cli.error(
                "--group-steps needs --boundary fit and burn, gradient, rolling or a CPU schedule"
            )
        if args.jax_static or args.jax_unroll > width or getattr(args, "hlo", False):
            cli.error(
                "--group-steps needs a scan with unroll at most the group size and no HLO dump"
            )
    jax_peer = not getattr(args, "reference", None) and getattr(args, "jax", True)
    if jax_peer and args.steps >= 2**31:
        cli.error("JAX steps must fit in int32")
    # Fail before capturing a graph or running all Rust prefixes. The JAX
    # process also checks the effective flag before it prepares any inputs.
    disabled = os.getenv("JAX_DISABLE_JIT", "").lower()
    if jax_peer and disabled in {"1", "true", "yes", "on", "t", "y"}:
        cli.error(JIT_REQUIRED)
    if args.jax_cpu_dispatch != "auto" and (cuda or not jax_peer):
        cli.error("--jax-cpu-dispatch needs a CPU JAX worker")
    if getattr(args, "jax_controls", False) and (width is None or not args.jax_powi):
        cli.error("--jax-controls needs --group-steps and --jax-powi")
    if args.jax_powi and not jax_peer:
        cli.error("--jax-powi needs a JAX worker")
    if args.jax_static and (
        args.boundary != "fit" or not jax_peer or args.jax_unroll != 1
    ):
        cli.error("--jax-static needs a whole JAX fit without scan unrolling")
    if args.jax_compact is None:
        # An explicit fit and a step can both use the exact live row count.
        # A scan needs one static shape, so compare packing separately.
        args.jax_compact = jax_peer and (args.boundary == "step" or args.jax_static)
    if args.jax_compact and not jax_peer:
        cli.error("compact JAX replay requires the JAX peer")
    if not 0 <= args.jax_unroll <= args.steps:
        cli.error("JAX unroll must be between 0 and the fit length")
    if args.jax_unroll != 1 and (
        args.boundary == "step"
        or getattr(args, "reference", None)
        or not getattr(args, "jax", True)
    ):
        cli.error("--jax-unroll needs a JAX worker and a whole fit")
    if args.workers is not None and args.workers < 1:
        cli.error("workers must be positive")
    if any(s < 0 or s >= 2**64 for s in seeds):
        cli.error("seed outside u64")
    if args.inference not in ("resident", "upload") and not cuda:
        cli.error("buffer reuse and graph inference require CUDA")
    if args.engine in ("exclusive", "graph", "rolling", "gradient") and not cuda:
        cli.error("this submission method requires CUDA")
    if not can_pause and args.boundary == "step":
        cli.error("this engine cannot pause between updates")


def configure_jax(jax, *, cpu_async=None):
    """Set worker options before the first device operation."""
    if jax.config.jax_disable_jit:
        raise ValueError(JIT_REQUIRED)
    if cpu_async is not None:
        jax.config.update("jax_cpu_enable_async_dispatch", cpu_async)
    jax.config.update("jax_default_matmul_precision", "highest")


def jax_options(args):
    """Both the profiler and the timer must invoke the same JAX program."""
    options = {
        "jax_unroll": args.jax_unroll,
        "jax_compact": args.jax_compact,
        "jax_static": args.jax_static,
        "jax_powi": args.jax_powi,
    }
    if getattr(args, "jax_controls", False):
        options["jax_controls"] = True
    if args.jax_cpu_dispatch != "auto":
        options["jax_cpu_async"] = args.jax_cpu_dispatch == "async"
    return options


def check_cpu_dispatch(args, header):
    if header.get("defer_losses", False) is not getattr(args, "defer_losses", False):
        raise ValueError("worker did not confirm the requested loss synchronization")
    if header.get("jax_controls", False) is not getattr(args, "jax_controls", False):
        raise ValueError("worker did not confirm the requested JAX controls")
    value = header.get("jax_cpu_async")
    if args.jax_cpu_dispatch != "auto" and value is not (
        args.jax_cpu_dispatch == "async"
    ):
        raise ValueError("worker did not confirm the requested JAX CPU dispatch")
    return value


def settings(args, task, method, seed):
    spec = {
        "task": task,
        "method": method,
        "seed": seed,
        "batch": args.batch,
        "engine": args.engine,
        "boundary": args.boundary,
        "inference": args.inference,
        "steps": args.steps,
        "hidden": args.hidden,
        "sync": args.sync,
    }
    if getattr(args, "group_steps", None) is not None:
        spec["group_steps"] = args.group_steps
    if getattr(args, "defer_losses", False):
        spec["defer_losses"] = True
    return spec


def boundary_label(spec):
    width = spec.get("group_steps")
    if control_groups.deferred_losses(spec):
        return f"group({width}) deferred"
    return spec["boundary"] if width is None else f"group({width})"


def require_host_result(header):
    """Reject workers that timed deferred TensorData handles."""
    data = header["problem"]
    rows = len(data["live"])
    columns = max(max(row, default=-1) for row in data["legal"]) + 1
    if min(rows, columns) <= 0 or header.get("host_head") != [rows, columns]:
        raise ValueError("rebuild q_control with a materialized host prediction head")
    return header


def check_spec(header, requested):
    actual = header["problem"]["spec"]
    defer = control_groups.deferred_losses(requested)
    if control_groups.check_residency(header) is not defer or any(
        k not in actual or actual[k] != v for k, v in requested.items()
    ):
        raise ValueError("worker did not honor the requested replay")


def workload_spec(spec):
    """Across reports only these execution choices may vary for one workload."""
    return {
        k: v
        for k, v in spec.items()
        if k not in ("engine", "boundary", "inference", "group_steps", "defer_losses")
    }


def replay_metadata(header, requested=None):
    """Identify both the exact run and the data shared by different executions."""
    if requested is not None:
        check_spec(header, requested)
    else:
        control_groups.check_residency(header)
    problem = header["problem"]
    spec = problem["spec"]
    return {
        "spec": spec,
        "workload_sha256": hashlib.sha256(
            json.dumps(
                [problem | {"spec": workload_spec(spec)}, header["weights"]],
                allow_nan=False,
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        "replay_sha256": hashlib.sha256(
            json.dumps([problem, header["weights"]], allow_nan=False).encode()
        ).hexdigest(),
    }


def validate_reference(data, reference, engine, inference):
    problem = data["problem"]
    expected = problem["spec"] | {"engine": engine, "inference": inference}
    if resident_input(problem["spec"]["inference"]) != resident_input(inference):
        raise ValueError("inference transfer contract differs between builds")
    if control_groups.check_residency(reference) is not control_groups.check_residency(
        data
    ) or reference["problem"] != (problem | {"spec": expected}):
        raise ValueError("replay or execution contract differs between builds")
    if (
        reference["weights"] != data["weights"]
        or reference["model_transfer"] != data["model_transfer"]
    ):
        raise ValueError("initial weights or transfer contract differs between builds")


def check_build(header, expected, gate):
    if header["backend"] != expected:
        raise ValueError("wrong comparison device")
    if gate and header.get("build", {}).get("debug_assertions") is not False:
        raise ValueError("performance gates require a release build of q_control")


def pair_order(blocks, seed=None):
    """True when the peer runs first. Start with Rust to establish the replay.

    Each two-pair group has one pair in each direction. The default is
    strict alternation. An explicit seed reverses half the groups (rounded
    down), reducing aliasing with periodic background work. Leave a final
    unpaired block in its usual position. Never inspect measured times.
    """
    groups = blocks // 2
    flipped = (
        set(random.Random(seed).sample(range(1, groups), groups // 2))
        if seed is not None
        else set()
    )
    return [bool(i % 2) != (i // 2 in flipped) for i in range(blocks)]


def binary_id(path):
    with path.open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def _programs(args):
    yield "program", args.program
    if getattr(args, "reference", None):
        yield "reference", args.reference
    elif getattr(args, "jax", True):
        # JAX versions alone cannot identify changes to the reference math,
        # its JIT boundary, or where the worker materializes the result.
        yield "jax_worker", JAX_WORKER


def check_programs(output, args):
    for name, program in _programs(args):
        if binary_id(program) != output[f"{name}_sha256"]:
            raise ValueError(f"{name} executable changed during the run")


def cubecl_environment(digest):
    # The tuner's workload key does not distinguish two builds of the
    # same dependency that assign different implementations to a key.
    prefix = os.environ.get("CUBECL_ENVIRONMENT") or "q-control"
    return f"{prefix}-{digest[:16]}"


def profile_environment(execution):
    env = os.environ.copy()
    if names := execution.get("cubecl_environments"):
        env["CUBECL_ENVIRONMENT"] = names["rust"]
    return env


def configure(args, *, cuda):
    # Pin before either framework initializes a runtime or a thread pool.
    # Never silently give the GPU queue consumer and its issuer one CPU.
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    workers = args.workers
    if workers is None:
        workers = (len(cpus) if cpus else os.cpu_count() or 1) if cuda else 1
    if cpus is not None:
        if workers > len(cpus):
            raise SystemExit("workers exceeds CPU allowance")
        cpus = cpus[:workers]
        os.sched_setaffinity(0, cpus)
    os.environ.update(
        JAX_PLATFORMS="cuda" if cuda else "cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        RAYON_NUM_THREADS=str(workers),
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    output = {
        "workers": workers,
        "affinity": cpus,
        "machine": platform.machine(),
        **{f"{name}_sha256": binary_id(path) for name, path in _programs(args)},
    }
    if cuda:
        output["cubecl_environments"] = {
            side: cubecl_environment(output[key])
            for side, key in (
                ("rust", "program_sha256"),
                ("reference", "reference_sha256"),
            )
            if key in output
        }
    return output


def read(worker):
    line = worker.stdout.readline()
    if not line:
        # stdout can close just before the kernel publishes the exit status.
        name = Path(worker.args[0]).name
        try:
            status = worker.wait(timeout=1)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"{name} closed its output before replying") from error
        raise RuntimeError(f"{name} exited with status {status} before replying")
    return json.loads(line)


def call(worker, command):
    worker.stdin.write(json.dumps(command, allow_nan=False) + "\n")
    worker.stdin.flush()
    return read(worker)


def _thread_time_ns():
    clock = getattr(time, "thread_time_ns", None)
    try:
        return clock() if clock is not None else None
    except (NotImplementedError, OSError):
        return None


def controller_request(samples, send, worker, request):
    """Observe one complete request, including IPC and JSON on the caller.

    Controller work can overlap the worker's run time and runnable wait.
    The two counters are descriptive and never adjust the measured calls.
    """
    start = time.perf_counter_ns()
    cpu = _thread_time_ns()
    result = send(worker, request)
    end_cpu = _thread_time_ns()
    wall_ns = time.perf_counter_ns() - start
    used = end_cpu - cpu if cpu is not None and end_cpu is not None else None
    samples.append(
        {
            "wall_ns": wall_ns,
            "thread_cpu_ns": used if used is not None and used >= 0 else None,
        }
    )
    return result


@contextmanager
def process(argv, **options):
    with subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, **options
    ) as worker:
        try:
            yield worker
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=25)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
                raise
        if worker.returncode:
            raise RuntimeError(f"control worker returned {worker.returncode}")
