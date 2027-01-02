"""Check full results, transfer costs, latency and memory in separate processes.

Run after building arbolearn_native in release mode. Only the JAX worker needs
arbolearn_jax. Use --native-only to run the same workloads with unmeasured oracles.
"""

import argparse
import json
import os
import platform
import sys
from contextlib import ExitStack
from pathlib import Path

from _isolated import JIT_REQUIRED, accelerator, fields, worker
from _regression.identity import check_workloads
from _regression.native import installed_package
from _regression.paired import (
    apply_holm,
    baseline_data,
    compare_blocks,
    summarize,
    valid_block,
)
from _regression.workloads import ALL_CASES, CASES, workloads
from _timing import balanced


def check_outputs(case, native, reference):
    import numpy as np

    if case.is_affine:
        actions = case.tree.actions if case.tree else 2
        shapes = [
            (case.rows,),
            (case.rows, actions),
            (case.rows, 1),
            (case.rows, actions),
            (case.rows, 1),
            (case.rows, actions, 1),
        ]
        names = ["action", "visits", "value", "improved", "policy_value", "qvalues"]
    elif case.units[0] == "steps":
        names, shapes = ["returns"], [(case.rows, case.width)]
    elif case.operation == "policy":
        names, shapes = ["policy", "value"], [(case.rows, case.width), (case.rows,)]
    else:
        names, shapes = ["value"], [(case.rows,)]
    errors = {}
    for name, shape, a, b in zip(names, shapes, native, reference, strict=True):
        discrete = name in {"action", "visits"}
        for output in (a, b):
            valid_type = (
                output.dtype.kind in "iu" if discrete else output.dtype == np.float64
            )
            if output.shape != shape or not valid_type or not np.isfinite(output).all():
                raise ValueError(f"invalid {name} output {output.shape} {output.dtype}")
            # Matching invalid results do not establish equivalence.
            if name == "action" and ((output < 0).any() or (output >= actions).any()):
                raise ValueError("invalid action index")
            if name in {"improved", "policy"} and (
                (output < 0).any()
                or (output > 1.0 + 2e-12).any()
                or (np.abs(output.sum(axis=1) - 1.0) > 2e-12).any()
            ):
                raise ValueError(f"invalid {name} probabilities")
            # Every affine root is live with at least two legal actions.
            # Bound each count before summing so even uint64 cannot wrap.
            if name == "visits" and (
                (output < 0).any()
                or (output > case.width).any()
                or (output.sum(axis=1, dtype=np.uint64) != case.width).any()
            ):
                raise ValueError("invalid visits for the per-root search budget")
        if discrete:
            np.testing.assert_array_equal(a, b, err_msg=name)
            errors[name] = 0
        else:
            np.testing.assert_allclose(
                a, b, atol=2e-12, rtol=0, equal_nan=False, err_msg=name
            )
            errors[name] = float(np.max(np.abs(a - b)))
    return errors


def same_output(a, b):
    """Compare logical rows exactly, including signed zero and the dtype."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def measure(case, args):
    unit, count = case.units
    stats = {"case": case.metadata(), "unit": unit, "count": count}
    engines = ["rust"] if args.native_only else ["rust", "jax"]
    if args.against_native:
        engines.append("control")
    blocks = {name: [] for name in engines}
    results = {}
    with ExitStack() as stack:
        calls = {
            name: stack.enter_context(
                worker(
                    "rust" if name == "control" else name,
                    case,
                    args.cuda,
                    args.seed,
                    args.warmup,
                    args.against_native if name == "control" else None,
                )
            )
            for name in engines
        }
        # Use the files actually loaded in the two interpreters. Two
        # distinct installations can legitimately have the same digest.
        if args.against_native and calls["rust"].extension.samefile(
            calls["control"].extension
        ):
            raise ValueError(
                "both workers loaded the same native extension, check PYTHONPATH and --against-native"
            )
        for index in range(args.blocks):
            for name in balanced(engines, index + 1):
                blocks[name].append(calls[name](args.repeat))
        for name in engines:
            info, results[name] = calls[name](0)
            if not all(valid_block(block, args.repeat) for block in blocks[name]):
                raise ValueError(f"invalid {name} timing block for {case.operation}")
            stats[name] = info | summarize(blocks[name], count)
    if case.is_affine:
        check_workloads(case.operation, *(stats[name] for name in engines))
    if args.native_only:
        if case.is_affine:
            oracle = {}
            replay = case.build("numpy", None, args.seed, metadata=oracle)
            check_workloads(case.operation, stats["rust"], oracle)
            reference = fields(replay())
        else:
            reference = fields(case.build("numpy", None, args.seed)())
    else:
        reference = results["jax"]
        stats["paired"] = compare_blocks(blocks["rust"], blocks["jax"])
    stats["max_abs_error"] = check_outputs(case, results["rust"], reference)
    if args.against_native:
        stats["control_error"] = check_outputs(case, results["control"], reference)
        # Equal maximum errors against the oracle can hide different results.
        # Check the two builds directly after their isolated workers exit.
        stats["control_identical"] = {
            name: same_output(a, b)
            for name, a, b in zip(
                stats["control_error"], results["rust"], results["control"], strict=True
            )
        }
        stats["previous"] = compare_blocks(blocks["rust"], blocks["control"])
        stats["previous_peak_ratio"] = (
            stats["rust"]["peak_mib"] / stats["control"]["peak_mib"]
        )
    return stats


def report(name, stats):
    print(
        f"{name} max_abs_error={max(stats['max_abs_error'].values()):.3g}", flush=True
    )
    if changed := [k for k, ok in stats.get("control_identical", {}).items() if not ok]:
        print("  bitwise differences from control:", ", ".join(changed), flush=True)
    for engine in ("rust", "jax", "control"):
        if engine not in stats:
            continue
        data = stats[engine]
        print(
            f"  {engine} median={data['median_us']:.3f}us p95={data['p95_us']:.3f}us "
            f"{data['per_second']:.0f} {stats['unit']}/s "
            f"peak_rss={data['peak_mib']:.1f}MiB gpu_resident_mib={data['gpu_resident_mib']}",
            flush=True,
        )
    for group in ("paired", "previous"):
        for metric, data in stats.get(group, {}).items():
            bounds = data["interval"]
            ci = (
                "unavailable"
                if bounds is None
                else f"[{bounds[0]:.3f},{bounds[1]:.3f}]"
            )
            print(
                f"  {group} {metric} median_ratio={data['median_ratio']:.3f} interval={ci}",
                flush=True,
            )


def requested(args):
    return dict(
        workloads(
            args.case,
            native_only=args.native_only,
            scan_order=args.scan_order,
            workers=args.workers,
        )
    )


def parse_args(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", nargs="+", choices=ALL_CASES, default=list(CASES))
    cli.add_argument(
        "--scan-order",
        choices=("serial", "parallel", "both"),
        default="both",
        help="compare against each requested JAX trace reduction separately",
    )
    cli.add_argument("--cuda", type=int)
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="use unmeasured oracles without JAX (omit JAX-only -packed and -formula suffixes)",
    )
    cli.add_argument("--blocks", type=int, default=12)
    cli.add_argument("--repeat", type=int, default=31, help="calls per block")
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--seed", type=int, default=20261225)
    cli.add_argument(
        "--workers", type=int, default=1, help="CPU core budget for both engines"
    )
    cli.add_argument("--json", type=Path)
    previous = cli.add_mutually_exclusive_group()
    previous.add_argument(
        "--against-native",
        type=Path,
        help="interleave a second installed build from this import directory",
    )
    previous.add_argument(
        "--baseline", type=Path, help="previous Rust timings under the same contract"
    )
    cli.add_argument(
        "--gate",
        action="store_true",
        help="fail on a slower median or p95 after Holm correction at 5 percent",
    )
    args = cli.parse_args(argv)
    # Reject an explicit opt-out before starting the first native worker.
    # The JAX process also checks the effective config before building a case.
    disabled = os.getenv("JAX_DISABLE_JIT", "").strip().lower()
    if not args.native_only and disabled in {"1", "true", "yes", "on", "t", "y"}:
        cli.error(JIT_REQUIRED)
    if args.native_only and any(
        case.tree and case.tree.reference != "indexed"
        for case in map(ALL_CASES.__getitem__, args.case)
    ):
        cli.error("omit JAX-only -packed and -formula suffixes with --native-only")
    if len(set(args.case)) != len(args.case):
        cli.error("duplicate cases")
    if min(args.blocks, args.repeat, args.warmup) < 1 or args.seed < 0:
        cli.error("expected positive timing counts and a nonnegative seed")
    if args.cuda is not None and args.cuda < 0:
        cli.error("expected a nonnegative CUDA index")
    if args.workers < 1 or (args.cuda is not None and args.workers != 1):
        cli.error("expected a positive worker count and one host worker for CUDA")
    if args.baseline and args.json and args.baseline.resolve() == args.json.resolve():
        cli.error("choose a new output file to preserve the baseline")
    if args.against_native:
        args.against_native = args.against_native.resolve()
        try:
            installed_package(args.against_native)
        except ValueError as exc:
            cli.error(f"--against-native: {exc}")
    if args.gate:
        tests = (
            2
            * len(requested(args))
            * (
                int(not args.native_only)
                + int(bool(args.baseline or args.against_native))
            )
        )
        if not tests:
            cli.error("--gate needs JAX or a previous Rust baseline")
        # Even unanimous signs must be able to pass the first Holm test.
        minimum = max(6, (20 * tests - 1).bit_length())
        if args.blocks < minimum or args.repeat < 20:
            cli.error(f"--gate needs at least {minimum} blocks and 20 calls per block")
    return args


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    affinity = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    if args.cuda is None and affinity is not None:
        if len(affinity) < args.workers:
            raise SystemExit("--workers exceeds the allowed CPU set")
        # Children inherit the mask before importing NumPy, JAX or Rust.
        affinity = affinity[: args.workers]
        os.sched_setaffinity(0, affinity)
    threads = {
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": str(args.workers),
    }
    os.environ.update(threads)
    output = {
        "version": 3,
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_affinity": affinity,
        "threads": threads,
        "accelerator": accelerator(args.cuda),
        "preallocate": os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"],
        "options": {
            k: v
            for k, v in vars(args).items()
            if k not in {"json", "baseline", "against_native"}
        },
        "results": {},
    }
    cases = requested(args)
    previous = baseline_data(args.baseline, output, cases) if args.baseline else {}
    for name, case in cases.items():
        data = measure(case, args)
        if previous:
            old = previous[name]
            rust = data["rust"]
            if case.is_affine:
                check_workloads(f"baseline {name}", rust, old)
            if old["numpy"] != rust["numpy"]:
                raise ValueError("incompatible baseline NumPy version")
            data["previous"] = compare_blocks(rust["blocks_ns"], old["blocks_ns"])
            data["previous_peak_ratio"] = rust["peak_mib"] / old["peak_mib"]
        output["results"][name] = data
        report(name, data)
    failures = apply_holm(output["results"])
    if args.json:
        args.json.write_text(json.dumps(output, allow_nan=False) + "\n")
    if failures:
        print("Slower after Holm correction:", ", ".join(failures))
        if args.gate:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
