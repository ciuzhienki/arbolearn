"""Join warm Nsight captures to a paired Rust queue experiment.

Give each control.py report followed by its reference and candidate
control_profile.py JSON files. Revalidate measurements before comparing
captures. Changes in work, dispatch, precision or transfers invalidate
an experiment intended to vary only the wait policy.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import control_table


def validate(report, trial, side, trace):
    build = "reference_build" if side == "reference" else "build"
    binary = "reference_sha256" if side == "reference" else "program_sha256"
    expected = {
        "scope": "warm",
        "backend": "rust",
        "operation": "train",
        "build": trial[build],
        "program_sha256": report[binary],
        "cubecl_environments": {"rust": report["cubecl_environments"][side]},
        **{key: report[key] for key in ("workers", "machine", "affinity")},
        **{key: trial[key] for key in ("workload_sha256", "replay_sha256", "spec")},
    }
    for key, value in expected.items():
        if trace[key] != value:
            raise ValueError(f"{side} trace differs from timing report in {key}")
    if "accelerator" in trace and (
        not trace["accelerator"] or trace["accelerator"] != report["accelerator"]
    ):
        raise ValueError("accelerator or driver mismatch")
    fits = trace["repeat"]
    if any(type(n) is not int or n < 1 for n in (fits, trace["warmup"])):
        raise ValueError("expected a warm capture with at least one fit")
    transfers = trace["transfers"]
    required = {"htod": 0, "dtoh": fits * trial["spec"]["steps"] * 4}
    if (
        trace["payload"]["required_bytes"] != required
        or any(trace["payload"]["extra_bytes"].values())
        or transfers.keys() != {"dtoh"}
        or transfers["dtoh"]["bytes"] != required["dtoh"]
        or transfers["dtoh"]["calls"] != fits
    ):
        raise ValueError("expected one loss vector per fit and no other copies")
    kernels = trace["kernel_breakdown"]
    if (
        not trace["checked_kernels"]
        or not kernels
        or any(type(g["calls"]) is not int or g["calls"] <= 0 for g in kernels.values())
        or sum(group["calls"] for group in kernels.values())
        != trace["kernels"]["calls"]
    ):
        raise ValueError("missing kernel counts")
    for prefix, count in trace["checked_kernels"].items():
        actual = sum(v["calls"] for k, v in kernels.items() if k.startswith(prefix))
        if actual != count:
            raise ValueError(f"inconsistent kernel dispatch for {prefix}")


def dispatch(trace):
    # CubeCL appends a build-specific token to generated kernel names.
    # Preserve the multiplicity and individual count of each specialization.
    return sorted(
        (re.sub(r"_[0-9a-f]{8}$", "", name), group["calls"])
        for name, group in trace["kernel_breakdown"].items()
    )


def row(side, trace):
    groups = trace["api_groups"]
    gaps = trace["host_gaps_over_500us"]
    return {
        "cpus": trace["workers"],
        "side": side,
        "device_checked": bool(trace.get("accelerator")),
        "profiler": trace.get("profiler"),
        "program": trace["program_sha256"][:12],
        "fits": trace["repeat"],
        "kernels": trace["kernels"]["calls"],
        "gpu_busy_ms": trace["gpu_busy_ms"],
        "gpu_span_ms": trace["gpu_span_ms"],
        "api_busy_ms": trace["host_api_busy_ms"],
        "gaps_over_500us": gaps["calls"],
        "gaps_ms": gaps["total_ms"],
        "launches": groups["launch"]["calls"],
        "launch_ms": groups["launch"]["total_ms"],
        "syncs": groups["synchronize"]["calls"],
        "sync_ms": groups["synchronize"]["total_ms"],
        "alloc_api": groups["allocate"]["calls"],
        "module_api": groups["module"]["calls"],
        "dtoh_bytes": trace["transfers"]["dtoh"]["bytes"],
    }


def compare(report, reference, candidate):
    control_table.check_report(report)
    control_table.check_measurements(report)
    (trial,) = report["results"].values()
    if (
        report["peer"] != "reference"
        or report["pair_unit"] != "process"
        or report["reference_sha256"] == report["program_sha256"]
        or trial["backend"] != "gpu"
        or trial["spec"]["engine"] != "burn"
        or trial["spec"]["boundary"] != "fit"
        or trial["reference_engine"] != "burn"
        or any(trial["weight_gap"].values())
        or any(trial["train"]["gap"].values())
    ):
        raise ValueError("need separate eager CUDA builds with matching fit results")
    validate(report, trial, "reference", reference)
    validate(report, trial, "rust", candidate)
    for key in ("build", "checked_kernels", "warmup", "repeat"):
        if reference[key] != candidate[key]:
            raise ValueError(f"unmatched {key}")
    if dispatch(reference) != dispatch(candidate):
        raise ValueError("unmatched kernel breakdown")
    rows = [row("reference", reference), row("rust", candidate)]
    for record in rows:
        if record["alloc_api"] or record["module_api"]:
            raise ValueError(
                "warm queue comparison observed allocation or module activity"
            )
        if any(
            not (0 <= v and math.isfinite(v))
            for k, v in record.items()
            if k.endswith("_ms")
        ):
            raise ValueError("invalid trace duration")
    for key in (
        "kernels",
        "launches",
        "dtoh_bytes",
        "syncs",
        "device_checked",
        "profiler",
    ):
        if rows[0][key] != rows[1][key]:
            raise ValueError(f"unmatched {key}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=3,
        metavar=("TIMINGS", "BASE", "TEST"),
        action="append",
        type=Path,
        required=True,
    )
    rows = [
        line
        for group in parser.parse_args().pair
        for line in compare(*(json.loads(p.read_bytes()) for p in group))
    ]
    table = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)


if __name__ == "__main__":
    main()
