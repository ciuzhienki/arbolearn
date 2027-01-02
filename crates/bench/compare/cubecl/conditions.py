"""Join per-pair scheduling and clock records without selecting timing samples.

Read control.py reports made with --cuda --diagnostics --max-clock-spread.
One row per pair, preserving measurement order across fresh workers and alternating blocks. This offline report does not run or filter a gate.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _regression.paired import compare_blocks, valid_block
from audits.control import clock_rows, same_value
from control_metrics import paired_diagnostics, thread_demand


def thread_costs(side, threads, calls, share):
    """CPU demand around the worker request, amortized over its timed calls.

    Threads can run concurrently and counters include request handling.
    A service thread need not appear when it consumed no observable time.
    """
    if not isinstance(threads, list):
        raise TypeError(f"missing {side} thread samples")
    cpu, wait, recorded = thread_demand(threads)
    service = [t["cpu_ms"] for t in threads if t["thread"].startswith("DSD-")]
    if not same_value(share, recorded):
        raise ValueError(f"inconsistent {side} runnable share")
    return {
        side + "_cpu_us": cpu * 1000 / calls if recorded is not None else None,
        side + "_runnable_us": wait * 1000 / calls if recorded is not None else None,
        side + "_service_cpu_us": sum(service) * 1000 / calls if service else None,
    }


def pairs(report, operation, *, include_threads=False):
    peer = report["peer"]
    for key, result in report["results"].items():
        case = result[operation]
        clocks = case["clocks"]
        timings, samples = paired_diagnostics(case, peer, "conditions")
        # Clock failures are still informative. Broken pairs and stale latency ratios would attribute a stall to the wrong request.
        if any(
            not valid_block(block, len(block)) for worker in timings for block in worker
        ):
            raise ValueError(f"invalid timings for {key}")
        ratios = compare_blocks(*timings)
        for metric, measured in ratios.items():
            if not same_value(case["paired"][metric]["ratios"], measured["ratios"]):
                raise ValueError(f"inconsistent {metric} ratios for {key}")
        if include_threads:
            _, threads = paired_diagnostics(case, peer, "blocks")
        rows = zip(
            zip(*samples, strict=True),
            clocks["relative_spread"],
            ratios["median"]["ratios"],
            ratios["p95"]["ratios"],
            *(case["scheduler"][name]["share"] for name in ("rust", peer)),
            *timings,
            strict=True,
        )
        for i, (readings, spread, middle, tail, left, right, rust, other) in enumerate(
            rows, 1
        ):
            if not rust or len(rust) != len(other):
                raise ValueError(f"unpaired calls in {key} block {i}")
            costs = {}
            if include_threads:
                for side, block, share in zip(
                    ("rust", "peer"), threads, (left, right), strict=True
                ):
                    costs.update(thread_costs(side, block[i - 1], len(rust), share))
            yield {
                "case": key,
                "op": operation,
                "unit": report["pair_unit"],
                "pair": i,
                "peer": peer,
                "calls": len(rust),
                "rust_us": median(rust) / 1000,
                "peer_us": median(other) / 1000,
                "median_ratio": middle,
                "p95_ratio": tail,
                "rust_wait_share": left,
                "peer_wait_share": right,
                "rust_mhz_before": readings[0].get("sm_mhz_before"),
                "rust_mhz_after": readings[0].get("sm_mhz_after"),
                "peer_mhz_before": readings[1].get("sm_mhz_before"),
                "peer_mhz_after": readings[1].get("sm_mhz_after"),
                "spread": spread,
                "limit": clocks["limit"],
                "matched": None if spread is None else spread <= clocks["limit"],
                **costs,
            }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", nargs="+", type=Path)
    output = cli.add_mutually_exclusive_group()
    output.add_argument("--operation", choices=("train", "infer"), default="train")
    output.add_argument("--clocks-only", action="store_true", help=clock_rows.__doc__)
    cli.add_argument(
        "--thread-costs",
        action="store_true",
        help="include CPU and runnable time per call from Linux scheduler counters",
    )
    args = cli.parse_args(argv)
    if args.clocks_only and args.thread_costs:
        cli.error("--thread-costs needs per-pair output")
    paths = args.reports
    if len({path.stem for path in paths}) != len(paths):
        cli.error("duplicate trial name")
    rows = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            # Check every retained endpoint before publishing ratios.
            # This also verifies the report's list of rejected operations.
            records = list(clock_rows(data))
            if not args.clocks_only:
                records = pairs(data, args.operation, include_threads=args.thread_costs)
            rows.extend({"trial": path.stem, **row} for row in records)
        except (
            OSError,
            ArithmeticError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
        ) as e:
            cli.error(f"{path.name}: invalid conditions report ({e})")
    if not rows:
        cli.error("no paired records")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: format(v, ".8g") if isinstance(v, float) else v for k, v in row.items()}
        )


if __name__ == "__main__":
    main()
