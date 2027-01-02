"""Compare completed, resident supervised updates in fresh Burn and JAX workers."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from _fixture import OBJECTIVES, SHAPES, check, check_recording, fixture

HERE = Path(__file__).resolve().parent
PEER = HERE / "jax_peer.py"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[4] / "crates/device/bench"))

import control_config as cfg
from _isolated import accelerator, sm_clock
from _regression.paired import compare_blocks, summarize, valid_block
from _review import WORKERS, initial_loss, verify
from audits.control import memory_evidence
from control import memory
from control_metrics import ATOL, RTOL
from control_results import maxima

TIMED = 33
PREFIXES = (TIMED, 0, 1, 129)


def check_rolling(width, gradient, cuda, group, objective=None, *, columns=False):
    check_recording(objective, gradient, width)
    if columns:
        check(
            type(width) is int and 1 < width < TIMED - 1,
            "--columns requires --rolling with multiple groups and updates per group",
        )
    if width is None:
        return
    check(
        cuda and group and not gradient,
        "--rolling requires --cuda --group and excludes --gradient",
    )
    check(
        type(width) is int and 1 <= width < TIMED and (TIMED - 1) % width == 0,
        f"--rolling must be a positive divisor of {TIMED - 1}",
    )


def rust_header(
    data, spec, backend, gradient=False, rolling=None, *, cpu_plan=False, columns=False
):
    check_rolling(
        rolling,
        gradient,
        backend == "gpu",
        spec.get("group", False),
        spec["objective"],
        columns=columns,
    )
    width = data.get("rolling_width")
    check(
        type(width) is type(rolling) and width == rolling, "Rust rolling width differs"
    )
    check(
        data.get("gradient_graph", False if rolling is None else None) is gradient,
        "Rust recording mode differs",
    )
    if gradient or rolling is not None:
        check(
            backend == "gpu"
            and data["build"].get("cube_adam") is True
            and data["build"].get("row_losses") is True,
            "expected a CUDA recording with device Adam and row losses",
        )
    check(data["spec"] == spec, "Rust worker changed the requested fixture")
    check(
        data.get("packed_schedule") is spec.get("group", False),
        "Rust resident training sequence differs",
    )
    cfg.check_build(data, backend, gate=True)
    build = data["build"]
    check(build.get("cpu_plan", False) is cpu_plan, "Rust CPU plan mode differs")
    check(
        build.get("packed_columns", False) is columns,
        "Rust replay column layout differs",
    )
    if cpu_plan:
        check(
            backend == "cpu"
            and build.get("cpu_fast") is True
            and build.get("mlp_plan") is True,
            "CPU plan needs the Flex worker with mlp-plan",
        )
    check(build.get("checked_gradients") is True, "expected checked gradients")
    if backend == "gpu":
        check(
            build.get("cube_blas") is True and build.get("eager_cuda") is True,
            "expected eager cube-blas for full-precision GPU products",
        )
    return fixture(data)


def jax_header(info, backend, powi, fingerprint, boundary):
    check(info.get("boundary") == boundary, "JAX completion boundary differs")
    cfg.check_build(info, backend, gate=False)
    check(info.get("fixture") == fingerprint, "JAX fixture changed")
    check(
        info.get("precision") == "highest" and info.get("x64") is False,
        "expected highest precision f32 products",
    )
    check(
        info.get("jit") is True and info.get("checked_gradients") is True,
        "expected JIT and gradient checks",
    )
    check(
        info.get("powi") is powi
        and (backend != "cpu" or info.get("cpu_async") is False),
        "JAX Adam or CPU dispatch configuration differs",
    )


def memory_report(trials):
    combined = {k: maxima([t["memory"][k] for t in trials]) for k in WORKERS}
    return memory_evidence(
        {"peer": "jax", "pair_unit": "process"},
        {"backend": trials[0]["backend"], "memory": combined, "starts": trials},
    )


def measure(workers, trial, args, spec, arrays, clock, *, keys=WORKERS):
    order = trial["order"]
    # Capture and JIT can both be lazy. Measure the first request separately, including IPC and all three warmup fits.
    for key in order:
        started = perf_counter_ns()
        cfg.call(workers[key], [TIMED, 3, False])
        trial.setdefault("first_call_ns", {})[key] = perf_counter_ns() - started
    # One prefix update initializes Adam before each 32-update timing sample.
    for steps in PREFIXES:
        n = args.repeat if steps == TIMED and not args.powi else 1
        records = {}
        for key in order:
            if steps == TIMED:
                cfg.call(workers[key], [TIMED, 3, False])
            timed = steps == TIMED and not args.powi
            before = clock() if timed and clock else None
            record = cfg.call(workers[key], [steps, n, True])
            if timed:
                after = clock() if clock else None
                trial.setdefault("sm_mhz", {})[key] = [before, after]
                check(valid_block(record["times_ns"], n), "bad timing block")
                trial.setdefault("times_ns", {})[key] = record["times_ns"]
            records[key] = record
        trial["checks"][str(steps)] = verify(
            records,
            arrays[0],
            arrays[-1],
            spec["objective"],
            steps,
            n,
            trial["reference_loss"],
            keys=keys,
        )
    trial["memory"] = {k: memory(workers[k], args.cuda) for k in keys}
    checks = trial["checks"]
    trial["matched"] = all(checks[str(i)]["close"] for i in (0, 1, TIMED))
    trial["trajectory_match"] = checks["129"]["close"]


def one(args, spec, execution, trial):
    backend = "gpu" if args.cuda else "cpu"
    program = [args.program]
    cpu_plan = execution.get("cpu_plan", False)
    columns = execution.get("packed_columns", False)
    if cpu_plan:
        program.append("--cpu-plan")
    elif args.gradient:
        program.append("--gradient")
    elif args.rolling is not None:
        program.extend(
            ["--rolling-columns" if columns else "--rolling", str(args.rolling)]
        )
    with ExitStack() as stack:
        workers = {}
        for key in trial["order"]:
            process = (
                cfg.process(program, env=cfg.profile_environment(execution))
                if key == "rust"
                else cfg.process([sys.executable, "-B", PEER])
            )
            workers[key] = stack.enter_context(process)
        data = cfg.call(workers["rust"], spec)
        fingerprint, arrays = rust_header(
            data,
            spec,
            backend,
            args.gradient,
            args.rolling,
            cpu_plan=cpu_plan,
            columns=columns,
        )
        info = cfg.call(
            workers["jax"],
            {
                "data": data,
                "powi": args.powi,
                "cpu_async": None if args.cuda else False,
            },
        )
        jax_header(
            info, backend, args.powi, fingerprint, "group" if args.group else "step"
        )
        for key, header in (("rust", data), ("jax", info)):
            workers[key].host_memory = header.get("host_memory") is True
        trial.update(
            gradient_graph=args.gradient,
            rolling_width=data.get("rolling_width"),
            packed_schedule=data["packed_schedule"],
            fixture=fingerprint,
            backend=backend,
            jax=info,
            build=data["build"],
            rust_setup_ns=data["setup_ns"],
            reference_loss=initial_loss(spec, arrays),
            checks={},
        )
        with sm_clock(args.cuda) as clock:
            measure(workers, trial, args, spec, arrays, clock)


def summarize_panel(report):
    trials = report["trials"]
    check(len({t["fixture"] for t in trials}) == 1, "fixture changed across pairs")
    report["matched"] = all(t["matched"] for t in trials)
    report["trajectory_match"] = all(t["trajectory_match"] for t in trials)
    report["memory"] = memory_report(trials)
    if report["powi"] or not (report["matched"] and report["trajectory_match"]):
        report["timing"] = "audit_only" if report["powi"] else "numerical_mismatch"
        for counter in report["memory"]:
            counter["paired_ratio"] = None
        return
    report["timing"] = "descriptive"
    times = {k: [t["times_ns"][k] for t in trials] for k in WORKERS}
    report["summary"] = {
        k: summarize(v, (TIMED - 1) * report["spec"]["shape"][0])
        for k, v in times.items()
    }
    report["paired"] = {
        metric: {k: result[k] for k in ("ratios", "median_ratio")}
        for metric, result in compare_blocks(times["rust"], times["jax"]).items()
    }


def execute(args):
    """Return the full report and the short-check status used in archived runs."""
    spec = {
        "shape": SHAPES[args.shape],
        "objective": args.objective,
        "rate": 0.004,
        "seed": args.seed,
    }
    if args.group:
        spec["group"] = True
    report = {
        "spec": spec,
        "boundary": "group" if args.group else "step",
        "timed_updates": TIMED - 1,
        "timed_loss_reads": 1 if args.group else TIMED - 1,
        "rust_update": "fit_prepared" if args.group else "update_prepared",
        "rolling_width": args.rolling,
        "jax_jit": "scan" if args.group else "step",
        "resident_batches_at_timing": dict.fromkeys(
            WORKERS, TIMED if args.group else 16
        ),
        "powi": args.powi,
        "rtol": RTOL,
        "atol": ATOL,
        "pairs": args.pairs,
        "trials": [],
    }
    try:
        columns = getattr(args, "columns", False)
        check_rolling(
            args.rolling,
            args.gradient,
            args.cuda,
            args.group,
            args.objective,
            columns=columns,
        )
        if args.gradient:
            check(args.cuda, "gradient replay requires CUDA")
            report["rust_update"] = (
                "CudaUpdate::fit" if args.group else "CudaUpdate::update"
            )
        elif args.rolling is not None:
            report["rust_update"] = "Sequence::finish"
        os.environ["JAX_ENABLE_X64"] = "false"
        execution = cfg.configure(args, cuda=args.cuda)
        # Archives require one execution configuration across reports.
        if getattr(args, "cpu_plan", False):
            check(
                not args.cuda and not args.gradient and args.rolling is None,
                "incompatible CPU plan",
            )
            execution["cpu_plan"] = True
            report["rust_update"] = (
                "CpuFit::fit" if args.group else "CpuFit::fit([batch])"
            )
        elif args.gradient:
            execution["gradient_graph"] = True
        elif args.rolling is not None:
            execution["rolling_width"] = args.rolling
            if columns:
                execution["packed_columns"] = True
        execution["supervised_jax_sha256"] = cfg.binary_id(PEER)
        execution["accelerator"] = accelerator(0 if args.cuda else None)
        report["execution"] = execution
        for reverse in cfg.pair_order(args.pairs, args.seed):
            trial = {"order": list(reversed(WORKERS) if reverse else WORKERS)}
            report["trials"].append(trial)
            one(args, spec, execution, trial)
        cfg.check_programs(execution, args)
        check(
            cfg.binary_id(PEER) == execution["supervised_jax_sha256"], "worker changed"
        )
        summarize_panel(report)
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as e:
        report.update(
            timing="invalid",
            matched=False,
            error={"type": type(e).__name__, "detail": str(e)},
        )
        return report, 2
    return report, int(not report["matched"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("objective", choices=OBJECTIVES)
    cli.add_argument(
        "shape", choices=SHAPES, help="tiny (1), odd (17) or wide (128 rows)"
    )
    cli.add_argument("--seed", type=int, default=41)
    cli.add_argument("--cuda", action="store_true")
    recording = cli.add_mutually_exclusive_group()
    recording.add_argument(
        "--cpu-plan", action="store_true", help="run the experimental CPU MLP fit"
    )
    recording.add_argument(
        "--gradient",
        action="store_true",
        help="replay a CUDA gradient graph with live Adam",
    )
    recording.add_argument(
        "--rolling",
        type=int,
        metavar="WIDTH",
        help="replay CUDA groups in windows of WIDTH updates (a divisor of 32)",
    )
    cli.add_argument(
        "--group",
        action="store_true",
        help="complete updates after the prefix as one group",
    )
    cli.add_argument(
        "--columns",
        action="store_true",
        help="pack the rows of each rolling group by field",
    )
    cli.add_argument("--powi", action="store_true", help="numerical audit only")
    cli.add_argument(
        "--legacy-exit",
        action="store_true",
        help="use the historical status through step 33 for .exit files (default includes step 129)",
    )
    cli.add_argument("--pairs", type=int, default=1)
    cli.add_argument("--repeat", type=int, default=31)
    args = cli.parse_args()
    if args.cpu_plan and args.cuda:
        cli.error("--cpu-plan requires CPU execution")
    if args.gradient and not args.cuda:
        cli.error("--gradient requires --cuda")
    try:
        check_rolling(
            args.rolling,
            args.gradient,
            args.cuda,
            args.group,
            args.objective,
            columns=args.columns,
        )
    except ValueError as e:
        cli.error(str(e))
    args.program = args.program.resolve()
    args.workers = 2 if args.cuda else 1
    if not (1 <= args.repeat <= 128 and args.pairs > 0 and 0 <= args.seed < 2**64):
        cli.error("expected 1..128 repeats, positive pair count and a u64 seed")
    report, status = execute(args)
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))
    if status or args.legacy_exit:
        return status
    return int(not report["trajectory_match"])


if __name__ == "__main__":
    sys.exit(main())
