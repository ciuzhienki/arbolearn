"""Measure two Rust workers on identical supervised updates and fresh seeds."""

import argparse
import json
import os
import random
from contextlib import ExitStack
from pathlib import Path

import panel as p

KEYS = ("rust", "reference")
CASES = (("ce", "odd"), ("mse", "wide"), ("soft", "tiny"))


def schedule(count, seed, *, group=True, joint=False):
    """Balance first position per case, permuting case order within seed."""
    shuffle = random.Random(seed)
    cases = [("joint", size) for size in p.SHAPES] if joint else list(CASES)
    order = p.cfg.pair_order(count, seed)
    for i, reverse in enumerate(order):
        shuffle.shuffle(cases)
        for objective, size in cases:
            spec = {"shape": p.SHAPES[size], "objective": objective}
            if group:
                spec["group"] = True
            spec.update(seed=seed + i, rate=0.004)
            yield f"{objective}-{size}", spec, list(reversed(KEYS) if reverse else KEYS)


def one(args, execution, spec, order, widths):
    trial = {"order": order, "checks": {}, "build": {}, "setup_ns": {}}
    commands = {"rust": args.program, "reference": args.reference}
    workers = {}
    with ExitStack() as stack:
        for key in order:
            env = os.environ.copy()
            cmd = [commands[key]]
            planned = args.cpu_plan if key == "rust" else args.reference_cpu_plan
            if planned:
                cmd.append("--cpu-plan")
            if args.cuda:
                env["CUBECL_ENVIRONMENT"] = execution["cubecl_environments"][key]
            columns = execution.get("packed_columns", {}).get(key, False)
            if width := widths[key]:
                cmd.extend(
                    ["--rolling-columns" if columns else "--rolling", str(width)]
                )
            worker = stack.enter_context(p.cfg.process(cmd, env=env))
            workers[key] = worker
            data = p.cfg.call(worker, spec)
            token, arrays = p.rust_header(
                data,
                spec,
                "gpu" if args.cuda else "cpu",
                rolling=widths[key],
                cpu_plan=planned,
                columns=columns,
            )
            p.check(trial.setdefault("fixture", token) == token, "fixtures differ")
            worker.host_memory = data.get("host_memory") is True
            trial["build"][key] = data["build"]
            trial["setup_ns"][key] = data["setup_ns"]
        trial["reference_loss"] = p.initial_loss(spec, arrays)
        with p.sm_clock(args.cuda) as clock:
            p.measure(workers, trial, args, spec, arrays, clock, keys=KEYS)
    return trial


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--cpu-plan", action="store_true")
    cli.add_argument("--reference-cpu-plan", action="store_true")
    cli.add_argument(
        "--joint",
        action="store_true",
        help="compare combined classification and regression on each shape",
    )
    cli.add_argument(
        "--step",
        dest="group",
        action="store_false",
        help="wait after each update on both workers (default is once per group)",
    )
    cli.add_argument("--rolling", type=int)
    cli.add_argument("--columns", action="store_true")
    cli.add_argument("--reference-columns", action="store_true")
    cli.add_argument(
        "--reference-rolling", type=int, help="defaults to --rolling on both sides"
    )
    cli.add_argument("--pairs", type=int, default=12)
    cli.add_argument("--repeat", type=int, default=31)
    cli.add_argument("--seed", type=int, default=461)
    args = cli.parse_args(argv)
    if min(args.pairs, args.repeat) < 1 or not 0 <= args.seed <= 2**64 - args.pairs:
        cli.error("invalid number of pairs, repetitions or first seed")
    if args.cuda and (args.cpu_plan or args.reference_cpu_plan):
        cli.error("CPU plans require CPU execution")
    if args.reference_rolling is None:
        args.reference_rolling = args.rolling
    widths = {"rust": args.rolling, "reference": args.reference_rolling}
    if args.joint and any(x is not None for x in widths.values()):
        cli.error("joint fits do not support recorded updates")
    columns = {"rust": args.columns, "reference": args.reference_columns}
    for side, width in widths.items():
        if width is not None and (not args.cuda or not args.group):
            cli.error("--rolling and --reference-rolling require --cuda without --step")
        try:
            p.check_rolling(width, False, args.cuda, args.group, columns=columns[side])
        except ValueError as e:
            cli.error(str(e))
    args.program = args.program.resolve()
    args.reference = args.reference.resolve()
    args.workers = 2 if args.cuda else 1
    args.powi = False
    execution = p.cfg.configure(args, cuda=args.cuda)
    if args.cpu_plan or args.reference_cpu_plan:
        execution["cpu_plan"] = {
            "rust": args.cpu_plan,
            "reference": args.reference_cpu_plan,
        }
    if any(columns.values()):
        execution["packed_columns"] = columns
    execution["accelerator"] = p.accelerator(0 if args.cuda else None)
    trials = []
    for case, spec, order in schedule(
        args.pairs, args.seed, group=args.group, joint=args.joint
    ):
        trial = one(args, execution, spec, order, widths)
        trials.append({"case": case, "spec": spec, **trial})
    p.cfg.check_programs(execution, args)
    report = {"execution": execution, "rolling": widths, "trials": trials}
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))
    return int(any(not (t["matched"] and t["trajectory_match"]) for t in trials))


if __name__ == "__main__":
    raise SystemExit(main())
