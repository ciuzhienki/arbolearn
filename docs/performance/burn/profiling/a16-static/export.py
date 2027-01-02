"""Recheck fresh static Q fits and retain both process and pooled measurements."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / "bench/compare/training"))
import control_table as table
from _timing import p95
from control_config import pair_order

SIDES = ("rust", "jax")


def processes(report, trial):
    order = pair_order(report["blocks"], report["order_seed"])
    rows = []
    for i, (reverse, start) in enumerate(zip(order, trial["starts"], strict=True)):
        if start["first"] != SIDES[reverse]:
            raise ValueError("incorrect process order")
        row = {"task": trial["spec"]["task"], "pair": i + 1, "first": start["first"]}
        for name in SIDES:
            row[f"{name}_setup_ns"] = start["setup_ns"][name]
            row[f"{name}_first_train_ns"] = start["first_ns"]["train"][name]
            for key in ("peak_mib", "gpu_resident_mib"):
                row[f"{name}_{key}"] = start["memory"][name][key]
            for op in ("train", "infer"):
                case = trial[op]
                times = case[name]["blocks_ns"][i]
                row[f"{name}_{op}_median_ns"] = median(times)
                row[f"{name}_{op}_p95_ns"] = p95(times)
                (window,) = case["diagnostics"][i]["conditions"][name]
                for key in ("sm_mhz_before", "sm_mhz_after"):
                    row[f"{name}_{op}_{key}"] = window[key]
        rows.append(row)
    for name in SIDES:
        ready = median(
            row[f"{name}_setup_ns"] + row[f"{name}_first_train_ns"] for row in rows
        )
        if trial["ready_ns"][name] != ready:
            raise ValueError(f"inconsistent setup plus first train for {name}")
    return rows


def tables(source):
    summary, pairs = [], []
    for task in ("lake", "inventory", "cliff"):
        path = source / f"explicit-{task}.json"
        report = json.loads(path.read_bytes())
        table.check_report(report)
        table.check_measurements(report)
        (trial,) = report["results"].values()
        spec = trial["spec"]
        if not (
            report["peer"] == "jax"
            and report["pair_unit"] == "process"
            and report["isolated_workers"]
            and report["first_operation"] == "train"
            and report["check_trace"]
            and report["check_repeats"]
            and spec["task"] == task
            and spec["engine"] == spec["inference"] == "graph"
            and spec["boundary"] == "fit"
            and trial["backend"] == "gpu"
            and not trial["model_transfer"]
            and trial["jax_static"]
        ):
            raise ValueError(f"unexpected execution contract for {task}")
        pairs.extend(processes(report, trial))
        for op in ("train", "infer"):
            row = table.observation(
                report, trial, op, "static", path.stem, table.device(report)
            )
            case = trial[op]
            disagree = [
                i
                for i, p in enumerate(trial["starts"])
                if p["policy_difference"][op]["states"]
            ]
            if disagree != case["policy_disagreement_pairs"]:
                raise ValueError(f"inconsistent policy disagreement count for {task}")
            row["policy_disagreement_pairs"] = len(disagree)
            for prefix, name in zip(("rust", "peer"), SIDES, strict=True):
                row[f"{prefix}_ready_ms"] = trial["ready_ns"][name] / 1e6
                for key in ("start", "mean", "q_rmse"):
                    row[f"{prefix}_{key}"] = case[name]["quality"][key]
            summary.append({k: table.cell(v) for k, v in row.items()})
    return {"summary": summary, "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, rows in tables(args.source).items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = args.out / f"{name}.csv"
        data = buf.getvalue().encode()
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            parser.error(f"stale {path.name}")


if __name__ == "__main__":
    main()
