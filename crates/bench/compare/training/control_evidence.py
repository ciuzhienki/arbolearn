"""Screen each control timing metric against a preselected slowdown margin."""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

import control_table
from _regression.paired import interval
from _timing import p95

METRICS = {"median": statistics.median, "p95": p95}
CONTEXT = (
    "trial",
    "device",
    "workers",
    "task",
    "method",
    "seed",
    "steps",
    "batch",
    "hidden",
    "op",
    "mode",
    "boundary",
    "peer",
    "transfer_model",
    "static",
    "compact",
    "jax_unroll",
    "powi",
    "jax_controls",
    "jax_cpu_async",
    "first_op",
    "sample",
    "isolated",
    "warmup",
    "warmup_ms",
    "blocks",
    "repeat",
    "program",
    "comparison",
    "worker",
    "replay",
)


def same_program(report, trial):
    """A shared binary alone does not imply the same execution path."""
    digest = report["program_sha256"]
    build = trial["build"]
    return (
        report["peer"] == "reference"
        and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
        and digest == report["reference_sha256"]
        and trial["reference_engine"] == trial["spec"]["engine"]
        and trial["reference_inference"] == trial["spec"]["inference"]
        and json.dumps(
            trial.get("reference_build", build), sort_keys=True, allow_nan=False
        )
        == json.dumps(build, sort_keys=True, allow_nan=False)
    )


def pooled_ratios(native, reference, statistic):
    """Full sample first, followed by deleting each aligned pair in turn."""

    def pooled(blocks, omit):
        return statistic(
            [t for i, block in enumerate(blocks) if i != omit for t in block]
        )

    yield pooled(native, None) / pooled(reference, None)
    if len(native) > 1:
        for i in range(len(native)):
            yield pooled(native, i) / pooled(reference, i)


def assess(report, case, metric, margin, *, control):
    """Preserve the original gate and distinguish inconclusive evidence."""
    gate = report["gates"]["timing"]
    native, peer = (case[key]["blocks_ns"] for key in ("rust", report["peer"]))
    pair = case["paired"][metric]
    point = pair["median_ratio"]
    pooled, *deleted = pooled_ratios(native, peer, METRICS[metric])
    limit = 1 + margin
    family = pair.get("family_size") if gate else None
    bounds = pair.get("family_interval") if gate else None
    low, high = bounds if bounds else (None, None)

    reasons = []
    if not gate:
        reasons.append("ungated")
    if report["pair_unit"] != "process":
        reasons.append("shared_process")
    if len(native[0]) < 20:
        reasons.append("few_calls")
    if gate and family is None:
        reasons.append("missing_family_size")
    if gate and "family_interval" not in pair:
        reasons.append("missing_family_interval")
    if bounds is None and interval(pair["ratios"], comparisons=family or 1) is None:
        reasons.append("insufficient_pairs")

    # The interval covers the median of paired block ratios. Deleting a pair diagnoses sensitivity of the pooled statistic, without inferring a new CI.
    eligible = not reasons and bounds is not None and bool(deleted)
    if low is not None and low <= limit < high:
        reasons.append("interval_crosses_limit")
    if pooled > limit:
        reasons.append("pooled_exceeds")
    if (point > limit) != (pooled > limit):
        reasons.append("pooled_conflict")
    if any((pooled > limit) != (x > limit) for x in deleted):
        reasons.append("sensitive_to_one_pair")

    if control:
        status = "control"
        if any(x > limit or x < 1 / limit for x in (point, pooled)):
            reasons.append("control_shift")
    elif eligible and low > limit:
        status = "outside"
    elif eligible and high <= limit and pooled <= limit and max(deleted) <= limit:
        status = "within"
    else:
        status = "unresolved"

    return {
        "metric": metric,
        "margin": margin,
        "limit": limit,
        "gated": gate,
        "legacy_holm": pair.get("holm_p") if gate else None,
        "legacy_regression": pair.get("regression") if gate else None,
        "family_size": family,
        "family_low": low,
        "family_high": high,
        "paired_ratio": point,
        "pooled_ratio": pooled,
        "drop_one_low": min(deleted, default=None),
        "drop_one_high": max(deleted, default=None),
        "status": status,
        "reasons": "|".join(reasons),
    }


def rows(path, margin, *, require_control=False):
    with path.open(encoding="utf-8") as src:
        report = json.load(src)
    control_table.check_report(report)
    hardware = control_table.device(report)
    control_table.check_measurements(report)
    for trial in report["results"].values():
        control = same_program(report, trial)
        if require_control and not control:
            raise ValueError("A/A requires the same Rust binary, build and modes")
        for op in ("train", "infer"):
            observed = control_table.observation(
                report, trial, op, "evidence", path.stem, hardware
            )
            context = {k: control_table.cell(observed[k]) for k in CONTEXT}
            for metric in METRICS:
                yield context | assess(
                    report, trial[op], metric, margin, control=control
                )


def check_status(table):
    """Control noise or a control alone cannot certify a timing margin."""
    statuses = set()
    for row in table:
        if row["status"] == "control":
            if row["reasons"]:
                return 3
        else:
            statuses.add(row["status"])
    if "outside" in statuses:
        return 1
    return 0 if statuses == {"within"} else 3


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--margin",
        type=float,
        required=True,
        help="maximum fractional slowdown, e.g. 0.05 for a 1.05 ratio",
    )
    cli.add_argument(
        "--aa",
        type=Path,
        action="append",
        default=[],
        help="require a same-binary, same-mode control report (repeatable)",
    )
    cli.add_argument(
        "--check",
        action="store_true",
        help="exit 1 for a timing regression beyond the margin, 3 for inconclusive evidence",
    )
    cli.add_argument("reports", nargs="*", type=Path)
    args = cli.parse_args(argv)
    if not math.isfinite(args.margin) or args.margin < 0:
        cli.error("--margin must be finite and nonnegative")
    paths = args.reports + args.aa
    if not paths:
        cli.error("supply at least one saved control report")
    if len({p.stem for p in paths}) != len(paths):
        cli.error("duplicate trial name")
    table = []
    for path in paths:
        try:
            table.extend(rows(path, args.margin, require_control=path in args.aa))
        except (
            OSError,
            ArithmeticError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            csv.Error,
        ) as e:
            cli.error(f"{path.name}: invalid control report ({e})")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return check_status(table) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
