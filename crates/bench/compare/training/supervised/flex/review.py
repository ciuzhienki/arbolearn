"""Check the archived Flex runs and regenerate their tables with the standard library."""

import argparse
import json
import lzma
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "archive")]

from _audit import finite, numerical, require
from _regression.paired import compare_blocks, interval, summarize, valid_block
from control_config import pair_order
from controls.review import CASES, SIDES, sha, table, timing

JOINT = {
    "joint-tiny": CASES["soft-tiny"],
    "joint-odd": CASES["ce-odd"],
    "joint-wide": CASES["mse-wide"],
}
REPEAT = 41


def check_trial(t):
    # The shared verifier names its baseline after the JAX worker.
    checks = t["checks"]
    rows = {n: row | {"jax": row["reference"]} for n, row in checks.items()}
    numerical(t | {"checks": rows}, t["spec"], REPEAT)
    require(t["matched"] and t["trajectory_match"], "failed comparison")
    for n, row in checks.items():
        require(
            row["rust"] == row["reference"]
            and row["rust"]["repeat"]["max_abs"] == 0
            and row["rust"]["losses"] == checks["129"]["rust"]["losses"][: int(n)]
            and row.get("disagreements", 0) == 0
            and all(gap["max_abs"] == 0 for gap in row["gap"].values()),
            "changed numerical result",
        )
    for side in SIDES:
        require(valid_block(t["times_ns"][side], REPEAT), "wrong timing block")
        require(t["sm_mhz"][side] == [None, None], "unexpected GPU clock")
        for k in ("setup_ns", "first_call_ns"):
            value = t[k][side]
            require(type(value) is int and value > 0, "invalid initialization time")
        memory = t["memory"][side]
        for field in ("peak_mib", "resident_mib", "anonymous_mib"):
            require(finite(memory[field]) and memory[field] > 0, "invalid host memory")
        require(
            memory["anon_huge_mib"] == 0 and memory["gpu_resident_mib"] is None,
            "unexpected memory sample",
        )


def restore(data, *, joint=False):
    shapes = JOINT if joint else CASES
    first, second = (1101, 1301) if joint else (701, 901)
    runs = (("group", first), ("step", first), ("step", second), ("group", second))
    groups = {(mode, case): [] for mode in ("group", "step") for case in shapes}
    inputs = {}
    reports = [json.loads(line) for line in data.splitlines()]
    cfg = reports[0]["execution"]
    build = reports[0]["trials"][0]["build"]["rust"]
    require(
        cfg["workers"] == 1
        and cfg["affinity"] == [14]
        and cfg["machine"] == "x86_64"
        and cfg["accelerator"] is None
        and cfg["program_sha256"] != cfg["reference_sha256"]
        and build["cpu_fast"]
        and build["mean_adjoint"]
        and build["row_losses"]
        and build["checked_gradients"]
        and not build["weighted_slope"]
        and not build["debug_assertions"],
        "wrong host or build",
    )
    for (mode, start), report in zip(runs, reports, strict=True):
        require(
            report["execution"] == cfg
            and report["rolling"] == dict.fromkeys(SIDES)
            and len(report["trials"]) == 12 * len(shapes),
            "changed configuration or trial count",
        )
        cases, shuffle = list(shapes), random.Random(start)
        trials = iter(report["trials"])
        for seed, reverse in enumerate(pair_order(12, start), start):
            shuffle.shuffle(cases)
            for case in cases:
                t = next(trials)
                spec = {
                    "seed": seed,
                    "shape": shapes[case],
                    "objective": case.split("-")[0],
                    "rate": 0.004,
                }
                if mode == "group":
                    spec["group"] = True
                require(
                    t["case"] == case
                    and t["spec"] == spec
                    and t["order"] == list(SIDES[::-1] if reverse else SIDES)
                    and t["build"] == dict.fromkeys(SIDES, build),
                    "changed inputs, order or build flags",
                )
                check_trial(t)
                record = (t["fixture"], t["reference_loss"], t["checks"])
                require(
                    re.fullmatch("[0-9a-f]{64}", t["fixture"])
                    and inputs.setdefault((case, seed), record) == record,
                    "different fixture or numerical record across boundaries",
                )
                groups[mode, case].append(t)
    require(len({row[0] for row in inputs.values()}) == 72, "duplicated fixture")
    return groups


def paired_ratios(trials):
    blocks = [[t["times_ns"][side] for t in trials] for side in SIDES]
    paired = compare_blocks(*blocks)
    return [paired[k]["ratios"] for k in ("median", "p95")]


def variation(trials):
    ratios = paired_ratios(trials)
    for start in (0, 12):
        yield " / ".join(
            f"{statistics.median(r[start : start + 12]):.4f}" for r in ratios
        )
    for r in ratios:
        yield " to ".join(f"{v:.4f}" for v in interval(r, comparisons=12))


def order_and_tails(trials):
    for first in SIDES:
        subset = [t for t in trials if t["order"][0] == first]
        yield " / ".join(f"{statistics.median(v):.4f}" for v in paired_ratios(subset))
    for side in SIDES:
        blocks = [t["times_ns"][side] for t in trials]
        stats = summarize(blocks, 32 * trials[0]["spec"]["shape"][0])
        counts = stats["pooled_p95"]["above_by_block"]
        seed = trials[counts.index(max(counts))]["spec"]["seed"]
        yield f"{seed} ({max(counts)}/{sum(counts)})"


def memory(trials):
    for key in ("peak_mib", "anonymous_mib"):
        values = [[t["memory"][s][key] for t in trials] for s in SIDES]
        yield " / ".join(f"{max(v):.3f}" for v in values)
        delta = [(a - b) * 1024 for a, b in zip(*values, strict=True)]
        yield " / ".join(f"{op(delta):+.0f}" for op in (min, statistics.median, max))


def quality(groups):
    heads = {"CE / Accuracy": ("ce", "accuracy"), "RMSE / MAE": ("rmse", "mae")}
    for (mode, case), trials in groups.items():
        if mode == "step":
            continue  # Both boundaries have the same checked outcomes.
        for label, metrics in heads.items():
            if metrics[0] not in trials[0]["checks"]["0"]["rust"]["quality"]:
                continue
            row = [case, label]
            for n in ("0", "33", "129"):
                values = [t["checks"][n]["rust"]["quality"] for t in trials]
                row.append(
                    " / ".join(
                        f"{statistics.mean(v[k] for v in values):.6f}" for k in metrics
                    )
                )
            yield row


def tables(groups):
    trials = next(iter(groups.values()))
    a, b = (trials[i]["spec"]["seed"] for i in (0, 12))
    sections = [
        ("P50,P95,Rows per Second,Paired Ratios,Lower Counts,First Request", timing),
        (f"Ratios at {a},Ratios at {b},P50 Interval,P95 Interval", variation),
    ]
    if trials[0]["spec"]["objective"] == "joint":
        sections.append(
            ("New First,Earlier First,New Tail,Earlier Tail", order_and_tails)
        )
    sections.append(("Peak RSS,RSS Change,Anonymous,Anonymous Change", memory))
    for header, render in sections:
        yield table(
            "Boundary,Case," + header, ((*k, *render(v)) for k, v in groups.items())
        )
    yield table("Case,Metrics,Initial,After 33,After 129", quality(groups))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--joint", action="store_true", help="check the shared output comparison"
    )
    args = cli.parse_args()
    root = HERE / "columns" if args.joint else HERE
    data = lzma.decompress((root / "runs.jsonl.xz").read_bytes())
    doc = (root / "README.md").read_text()
    require(sha(data) in doc, "different source reports")
    groups = restore(data, joint=args.joint)
    for block in tables(groups):
        output = "\n".join(block)
        require(output in doc, "stale summary")
        print(output, end="\n\n")


if __name__ == "__main__":
    main()
