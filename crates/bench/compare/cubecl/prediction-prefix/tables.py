"""Verify the compact paired comparisons or rebuild all tables from raw runs."""

import argparse
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import measure
from _regression.paired import apply_holm, sign_probability
from _timing import p95
from four import FOUR
from inspect_prefix import inspect
from wide import WIDE, WINDOW, window_layouts

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[4] / "docs/performance/burn/profiling/a16-prediction-prefix"
sys.path.insert(0, str(Path.cwd() / "crates/bench/compare/cubecl/workspace"))
from export import publish

PHASES = {
    "pilot": (measure, 10, ("dense", "prefix")),
    "four": (FOUR, 12, FOUR.arms),
    "wide": (WIDE, 12, WIDE.arms),
    "window": (WINDOW, 12, WINDOW.arms),
}


def panels(phase):
    return (FOUR if phase == "pilot" else PHASES[phase][0]).panels


def compact(rows, phases):
    """Recompute family intervals and slowdown tests from paired block quantiles."""
    output = []
    records = iter(rows)
    for phase in phases:
        module, count, arms = PHASES[phase]
        tests = defaultdict(lambda: {"paired": {}})
        for model, (_, _, _, requests) in panels(phase).items():
            for j, active in enumerate(requests):
                for i in range(count):
                    row = next(records, None)
                    if row is None:
                        raise ValueError("incomplete paired blocks")
                    if (
                        row["phase"],
                        row["model"],
                        int(row["rows"]),
                        int(row["run"]),
                    ) != (phase, model, active, i + 1):
                        raise ValueError("incomplete or reordered comparison blocks")
                    expected = (
                        arms[(i + j) % 2]
                        if phase == "pilot"
                        else arms[int(module.order[(i + j) % len(module.order)][0])]
                    )
                    if row["first"] != expected:
                        raise ValueError("unexpected first arm")
                    contrasts = (
                        (("prefix", "dense"),)
                        if phase == "pilot"
                        else module.comparisons
                    )
                    for left, right in contrasts:
                        pair = tests[model, active, left, right]["paired"]
                        for metric in ("median", "p95"):
                            x, y = (
                                float(row[f"{arm}_{metric}_ns"])
                                for arm in (left, right)
                            )
                            if not (0 < x < float("inf") and 0 < y < float("inf")):
                                raise ValueError("invalid quantile")
                            pair.setdefault(metric, {"ratios": []})["ratios"].append(
                                x / y
                            )
        for case in tests.values():
            for stats in case["paired"].values():
                stats["worse"] = sum(r > 1 for r in stats["ratios"])
                stats["p"] = sign_probability(stats["worse"], count)
        apply_holm(tests)
        for (model, active, left, right), case in tests.items():
            for metric, data in case["paired"].items():
                low, high = data["family_interval"]
                output.append(
                    {
                        "phase": phase,
                        "model": model,
                        "rows": active,
                        "left": left,
                        "right": right,
                        "metric": metric,
                        "pairs": count,
                        "slower_pairs": data["worse"],
                        "median_ratio": median(data["ratios"]),
                        "family_low": low,
                        "family_high": high,
                        "holm_p": data["holm_p"],
                        "regression": data["regression"],
                    }
                )
    if next(records, None) is not None:
        raise ValueError("unexpected comparison blocks")
    return output


def traces(phase, folder, arms, queue, layouts):
    for model in panels(phase):
        control = None
        for arm in arms:
            path = folder / f"{model}-{arm}.sqlite"
            trace = inspect(path, model, arm, layouts.get(model))
            topology = ("api", "synchronization", "kernels", "streams")
            counts = tuple(trace[key] for key in topology)
            control = control or counts
            moves = trace["transfers"]
            queue.append({"phase": phase, "model": model, "arm": arm, **trace["queue"]})
            if counts != control or set(moves) != {"htod", "dtoh"}:
                raise ValueError("changed driver, kernel or transfer topology")
            yield {
                "phase": phase,
                "model": model,
                "arm": arm,
                "graphs": trace["launches"],
                "kernels": trace["kernels"],
                "event_sync": trace["synchronization"]["event"],
                "context_sync": trace["synchronization"]["context"],
                "streams": trace["streams"],
                "kernel_ns": trace["kernel_ns"],
                **trace["intervals"],
                **{
                    f"{k}_{field}": moves[k][field]
                    for k in ("htod", "dtoh")
                    for field in ("calls", "bytes", "ns")
                },
                **trace["tails"],
                "trace_sha256": trace["sha256"],
            }


def blocks(phase, trials, arms):
    for model, (_, _, _, requests) in panels(phase).items():
        for active in requests:
            for i, trial in enumerate(trials, 1):
                samples = defaultdict(list)
                for row in trial:
                    if (row["model"], row["rows"]) != (model, active):
                        continue
                    arm = (
                        row["arm"]
                        if phase != "pilot"
                        else "prefix"
                        if row["prefix"]
                        else "dense"
                    )
                    samples[arm].extend(row["times_ns"])
                item = {
                    "phase": phase,
                    "model": model,
                    "rows": active,
                    "run": i,
                    "first": next(iter(samples)),
                }
                for arm in FOUR.arms if phase == "pilot" else arms:
                    for name, metric in (("median", median), ("p95", p95)):
                        item[f"{arm}_{name}_ns"] = (
                            metric(samples[arm]) if arm in arms else ""
                        )
                yield item


def load(phase, root, out):
    module, count, arms = PHASES[phase]
    folder = root / "measure"
    trials = []
    paths = [folder / f"pair-{i + 1:02}.json.gz" for i in range(count)]
    if sorted(folder.glob("pair-*.json.gz")) != paths:
        raise ValueError("unexpected process count")
    identity = None
    for i, path in enumerate(paths):
        with gzip.open(path) as stream:
            data = json.load(stream)
        digest, gpu = data["program_sha256"], data["accelerator"]
        identity = identity or (digest, gpu)
        if identity != (digest, gpu) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("inconsistent program or accelerator")
        tag, order = (
            ("first_prefix", bool(i % 2))
            if phase == "pilot"
            else ("rotation", i % len(module.order))
        )
        if (
            data[tag] != order
            or data["period_ns"] != measure.PERIOD
            or data["clock_rule"] != measure.RULE
        ):
            raise ValueError("changed order or clock rule")
        raw = data["results"]
        trial = list(module.checked([dict(row) for row in raw], data["clocks"], order))
        if raw != trial:
            raise ValueError("clock bracket mismatch")
        trials.append(trial)
        windows = [x["clock"] for x in trial]
        mhz = [
            w[k]
            for w in windows
            for k in ("sm_mhz_min", "sm_mhz_max")
            if w[k] is not None
        ]
        out["runs.csv"].append(
            {
                "phase": phase,
                "run": i + 1,
                "order": int(order),
                "windows": len(trial),
                "covered": sum(w["covered"] for w in windows),
                "inside_min": min(w["inside"] for w in windows),
                "max_gap_ns": max(
                    (w["max_gap_ns"] for w in windows if w["max_gap_ns"] is not None),
                    default="",
                ),
                "min_mhz": min(mhz, default=""),
                "max_mhz": max(mhz, default=""),
                "min_warm_ns": min(x["warm_ns"] for x in trial),
                "accelerator": " ".join(gpu),
                "program_sha256": digest,
            }
        )
    summary = module.summary(trials)
    if json.loads(json.dumps(summary)) != json.loads(
        (folder / "summary.json").read_bytes()
    ):
        raise ValueError("paired summary mismatch")
    out["blocks.csv"].extend(blocks(phase, trials, arms))
    for name, x in summary["cases"].items():
        model, active = name.split("/")
        for arm in arms:
            out["pooled.csv"].append(
                {
                    "phase": phase,
                    "model": model,
                    "rows": int(active),
                    "arm": arm,
                    **{k: x[arm][k] for k in ("median_us", "p95_us", "per_second")},
                }
            )
    layouts = window_layouts(trials) if phase == "window" else {}
    entries = traces(phase, root / "nsys", arms, out["queue.csv"], layouts)
    out["traces.csv"].extend(entries)
    return summary["cases"]


def tables(phases, roots):
    out = defaultdict(list)
    source = {
        phase: load(phase, root, out) for phase, root in zip(phases, roots, strict=True)
    }
    out["paired.csv"] = compact(out["blocks.csv"], phases)
    for row in out["paired.csv"]:
        key = "paired" if row["phase"] == "pilot" else row["left"] + "/" + row["right"]
        case = source[row["phase"]][f"{row['model']}/{row['rows']}"][key][row["metric"]]
        if any(
            row[k] != case[k] for k in ("median_ratio", "holm_p", "regression")
        ) or case["family_interval"] != (row["family_low"], row["family_high"]):
            raise ValueError("compact and raw comparisons disagree")
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for name in ("wide", "window"):
        mode.add_argument(f"--{name}", dest="phase", action="store_const", const=name)
    cli.add_argument("--raw", nargs="+", metavar="DIR", type=Path)
    cli.add_argument("--write", type=Path, help="publish into a new directory")
    args = cli.parse_args()
    phases = (args.phase,) if args.phase else ("pilot", "four")
    docs = DOCS / args.phase if args.phase else DOCS
    if not args.raw:
        if args.write:
            cli.error("--write needs the raw data")
        with (docs / "blocks.csv").open(newline="") as f:
            publish({"paired.csv": compact(csv.DictReader(f), phases)}, False, docs)
        return
    if len(args.raw) != len(phases):
        cli.error("expected directories for " + ", ".join(phases))
    out = tables(phases, args.raw)
    if args.write:
        args.write.mkdir(parents=True)
    publish(out, bool(args.write), args.write or docs)


if __name__ == "__main__":
    main()
