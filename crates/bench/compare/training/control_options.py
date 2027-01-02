"""Measure warm control learning and inference against the same replay data.

The Rust binary also works by itself. --reference compares two builds without JAX.
"""

import argparse
import math
from pathlib import Path

from control_config import (
    ENGINES,
    INFERENCE,
    METHODS,
    TASKS,
    execution_options,
    resident_input,
    validate_execution,
)


def gate_tests(args):
    """Holm family size for timing metrics and independent policy returns."""
    tasks = len(args.task) * len(args.method)
    timing = 4 * tasks * len(args.seed) if args.gate else 0
    return timing + (2 * tasks if args.policy_gate else 0)


def measurement_settings(args):
    """Keep requested conditions separate from the workers' observed results."""
    scope = "fresh_pairs" if args.fresh_pairs else "within_process"
    if args.warmup_source != "self":
        scope = "shared_warmup_sensitivity"
    return {
        "timing_scope": scope,
        "pair_unit": "process" if args.fresh_pairs else "block",
        "isolated_workers": args.isolate_workers,
        "order_seed": args.order_seed,
        "blocks": args.blocks,
        "warmup": args.warmup,
        "warmup_order": "same_as_first_block"
        if args.isolate_workers
        else "reverse_of_first_block",
        "warmup_ms": args.warmup_ms,
        "warmup_source": args.warmup_source,
        "first_operation": args.first_operation,
        "precondition_with_training": args.precondition_with_training,
        "calls_per_block": {"train": args.repeat, "infer": args.infer_repeat},
        "jax_cpu_dispatch": None if args.reference else args.jax_cpu_dispatch,
        "diagnostics_enabled": args.diagnostics,
        "max_clock_spread": args.max_clock_spread,
        "max_runnable_share": args.max_runnable_share,
    }


def options(argv=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Each worker records all initial --warmup durations per operation. "
            "Only the final call in each request returns predictions and losses. "
            "The first explicit inference request can follow model evaluation during training. "
            "JSON distinguishes requested jax_cpu_dispatch from reported jax_cpu_async."
        ),
    )
    cli.add_argument(
        "program", type=Path, help="release build of the q_control example"
    )
    cli.add_argument(
        "--task",
        nargs="+",
        choices=TASKS,
        default=["lake", "cliff", "inventory"],
    )
    cli.add_argument("--method", nargs="+", choices=METHODS, default=["double"])
    cli.add_argument("--seed", nargs="+", type=int, default=[41])
    execution_options(cli, profile=False)
    cli.add_argument(
        "--reference",
        type=Path,
        help="second q_control release binary instead of the JAX peer",
    )
    cli.add_argument(
        "--reference-engine",
        choices=ENGINES,
        help="run another execution strategy in the reference binary",
    )
    cli.add_argument(
        "--reference-inference",
        choices=INFERENCE,
        help="compare another inference mode with the same device residency",
    )
    cli.add_argument("--blocks", type=int, default=12)
    cli.add_argument(
        "--first-operation",
        choices=("train", "infer"),
        default="infer",
        help="measure this operation first in each worker and report setup plus its first timed call",
    )
    cli.add_argument(
        "--warmup-ms",
        type=int,
        help="minimum extra worker time before each measured block, after initial warmup (1000 ms for a CUDA gate, 250 for other fresh CUDA pairs, otherwise 0)",
    )
    cli.add_argument(
        "--warmup-source",
        choices=("self", "rust", "peer"),
        default="self",
        help="rust or peer supplies extra work for both blocks in a CUDA sensitivity check. Requires non-isolated workers and excludes --gate",
    )
    cli.add_argument(
        "--precondition-with-training",
        action="store_true",
        help="run untimed fits before both operations on CUDA, after their own warmup. Measures short inference after sustained training",
    )
    cli.add_argument(
        "--order-seed",
        type=int,
        help="imply --fresh-pairs and balance measurement order within each two-pair group. The first pair starts with Rust to establish the replay",
    )
    cli.add_argument(
        "--fresh-pairs",
        action="store_true",
        help="restart both workers for each block, alternating their order unless --order-seed is set",
    )

    cli.add_argument(
        "--isolate-workers",
        action=argparse.BooleanOptionalAction,
        help="stop each worker before starting its peer (implies --fresh-pairs, default for fresh CUDA pairs)",
    )
    cli.add_argument("--cuda", action="store_true", help="use GPU 0 in both processes")
    cli.add_argument(
        "--max-clock-spread",
        type=float,
        help="require four SM clock readings bracketing both CUDA worker requests with (max-min)/max at most this fraction. Changes inside a block can go undetected",
    )
    cli.add_argument(
        "--gate",
        action="store_true",
        help="check the full trace and test for slower timings across independent worker pairs. A non-rejection does not establish equivalence",
    )
    cli.add_argument(
        "--policy-gate",
        action="store_true",
        help="fail on lower mean or starting-state return across independent seeds",
    )
    cli.add_argument(
        "--check-trace",
        action="store_true",
        help="check all losses and legal Q values across peers and repeated reports at the inference tolerances",
    )
    cli.add_argument(
        "--diagnostics",
        action="store_true",
        help="record scheduler and allocator counters outside timing. Linux thread scans surround the clock readings",
    )
    cli.add_argument(
        "--max-runnable-share",
        type=float,
        help="reject missing thread samples and excessive runnable wait as a fraction of CPU plus wait time per request",
    )
    cli.add_argument(
        "--infer-repeat",
        type=int,
        help="separate call count per inference block for both peers (default --repeat)",
    )
    cli.add_argument(
        "--json",
        type=Path,
        help="save all initial warmup and measured call durations, extra warmup totals, sampling conditions and gate diagnostics",
    )
    # Include two post-compile calls in each fresh timing pair by default.
    cli.set_defaults(warmup=None)
    args = cli.parse_args(argv)
    if args.warmup is None:
        args.warmup = 3 if args.gate else 2
    args.fresh_pairs |= (
        args.gate or bool(args.isolate_workers) or args.order_seed is not None
    )
    if args.isolate_workers is None:
        args.isolate_workers = args.cuda and args.fresh_pairs
    if args.warmup_ms is None:
        args.warmup_ms = 0
        if args.cuda and args.fresh_pairs:
            args.warmup_ms = 1000 if args.gate else 250
    if args.max_clock_spread is not None and (
        not args.cuda or not 0 <= args.max_clock_spread < 1
    ):
        cli.error("--max-clock-spread needs --cuda and a fraction in [0,1)")
    if args.max_runnable_share is not None:
        if not 0 <= args.max_runnable_share < 1:
            cli.error("--max-runnable-share needs a fraction in [0,1)")
        args.diagnostics = True
    if args.warmup_source != "self" and args.gate:
        cli.error(
            "--gate requires --warmup-source self. Use --check-trace for shared warmup diagnostics"
        )
    if args.warmup_source != "self" and (
        not args.cuda or args.isolate_workers or args.warmup_ms <= 0
    ):
        cli.error(
            "--warmup-source rust/peer needs --cuda, --no-isolate-workers and a positive warmup budget"
        )
    if args.warmup_ms < 0:
        cli.error("--warmup-ms cannot be negative")
    if args.precondition_with_training and (
        not args.cuda or args.first_operation != "train" or args.warmup_ms <= 0
    ):
        cli.error(
            "--precondition-with-training needs --cuda, --first-operation train and a positive warmup budget"
        )
    args.check_trace |= args.gate
    args.check_repeats = args.check_trace or args.policy_gate
    validate_execution(cli, args, args.cuda, args.seed)
    if args.reference_engine or args.reference_inference:
        if not args.reference:
            cli.error("reference options need --reference")
        peer = argparse.Namespace(**vars(args))
        peer.engine = args.reference_engine or args.engine
        peer.inference = args.reference_inference or args.inference
        validate_execution(cli, peer, args.cuda, args.seed)
        if resident_input(args.inference) != resident_input(peer.inference):
            cli.error("both inference modes must transfer the same inputs")
        if args.cuda and (args.engine == "schedule") != (peer.engine == "schedule"):
            cli.error("both training modes must transfer the same models")
    if args.infer_repeat is None:
        args.infer_repeat = args.repeat
    if args.infer_repeat < 1:
        cli.error("--infer-repeat must be positive")
    if args.blocks < 1:
        cli.error("blocks must be positive")
    axes = (args.task, args.method, args.seed)
    if any(len(xs) != len(set(xs)) for xs in axes):
        cli.error("duplicate task, method or seed")
    # A one-sided sign test cannot reach the smallest Holm threshold
    # unless even all losses in that metric could be significant.
    tests = gate_tests(args)
    minimum = math.ceil(math.log2(20 * tests)) if tests else 0
    if args.gate and (
        min(args.repeat, args.infer_repeat) < 20 or args.blocks < minimum
    ):
        cli.error(
            f"timing gate needs at least 20 calls per block and {minimum} independent blocks"
        )
    if args.policy_gate and len(args.seed) < minimum:
        cli.error(f"policy gate needs at least {minimum} distinct seeds")
    return args
