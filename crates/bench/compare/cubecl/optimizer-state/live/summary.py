"""Recompute A16 process statistics with the Python standard library."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

import live_jax as live
from _regression.paired import compare_blocks, valid_block
from live_jax import p95, require
from measure import PANELS

ARCHIVE = live.ROOT / "docs/performance/burn/profiling/a16-live-groups"
GAPS = [
    "max_abs_loss",
    "max_scaled_loss",
    "online",
    "target",
    "next_online",
    "next_target",
    "next_loss",
]


def rows(path):
    def unique(items):
        data = dict(items)
        require(len(items) == len(data), "repeated field")
        return data

    return [
        json.loads(line, object_pairs_hook=unique)
        for line in path.read_text().splitlines()
    ]


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def times(blocks, case):
    count = case["timed_groups"]
    require(all(valid_block(b, count) for b in blocks), "bad timing block")
    updates = count * case["width"]
    return {
        "p50_ms": median(median(b) for b in blocks) / 1e6,
        "p95_ms": median(p95(b) for b in blocks) / 1e6,
        "updates_s": median(updates * 1e9 / sum(b) for b in blocks),
    }


def ratios(left, right):
    tests = compare_blocks(left, right)
    return {
        key: {k: r[k] for k in ("median_ratio", "interval", "p")}
        | {
            "higher": sum(x > 1 for x in r["ratios"]),
        }
        for key, r in tests.items()
    }


def gradient(data, size):
    require(len(data) == size * 2, "incomplete Rust panel")
    samples = {task: ([], []) for task in live.CASES}
    for i, item in enumerate(data):
        r = item["report"]
        task = ("lake", "cliff", "cliff", "lake")[i % 4]
        case = live.design(task)
        require(item["exit"] == 0 and item["round"] == i // 2 + 1, "bad round")
        spec = {k: r[k] for k in case} | {"method": r["method"].lower()}
        require(spec == case and r["close"] is True, "wrong Rust case")
        gaps = [r[k] for k in GAPS]
        require(all(finite(x) and x >= 0 for x in gaps), "bad gap")
        require(gaps[0] >= gaps[1] and max(gaps[1:]) <= 2e-5, "Rust gate failed")
        columns = zip(*r["gradient_live_ns"], strict=True)
        for target, column in zip(samples[task], columns, strict=True):
            target.append(list(column))
    return {
        task: {
            "gradient": times(before, live.design(task)),
            "live": times(after, live.design(task)),
            "gradient_over_live": ratios(before, after),
        }
        for task, (before, after) in samples.items()
    }


def quality(policy):
    changed = policy["changed_states"]
    require(len(set(changed)) == len(changed) <= policy["states"], "bad policy")
    require(finite(policy["max_abs_q"]) and policy["max_abs_q"] >= 0, "bad Q")
    result = {"changed": len(changed)}
    for metric in ("start", "mean", "q_rmse"):
        a, b = (policy[arm][metric] for arm in ("rust", "jax"))
        require(finite(a) and finite(b), "bad policy score")
        if not changed and metric != "q_rmse":
            require(a == b, "same action map has different returns")
        result[metric] = a - b
    return result


def check(row, repeat, case):
    first = row["first_bad"]
    require(type(row["pass_gate"]) is bool, "missing gate")
    if first is not None:
        require(
            not row["pass_gate"]
            and type(first) is int
            and 1 <= first <= case["next_step"],
            "bad failure step",
        )
    require(row["trajectories"] == repeat and row["repeat_same"] is True, "bad repeats")
    for arm in ("rust", "jax"):
        require(valid_block(row[arm + "_ns"], case["timed_groups"]), "bad group times")
        rss = row[arm + "_rss_kib"]
        require(type(rss) is int and rss > 0, "bad RSS")
    return check_peer(row, row["input_sha256"])


def check_peer(row, inputs):
    """Validate both standalone and paired process records."""
    for name, value in (("trajectory", row["trajectory"]), ("input_sha256", inputs)):
        require(re.fullmatch("[0-9a-f]{64}", value), f"bad {name}")
    for name in ("peak_loss", "peak_weight"):
        require(finite(row[name]) and row[name] >= 0, f"bad {name}")
    require(
        set(row["policy"]) == {"online", "next_online", "target"}, "bad checkpoints"
    )
    return {k: quality(p) for k, p in row["policy"].items()}


def panel_result(panel, data):
    task, size, repeat, *_ = PANELS[panel]
    case = live.design(task)
    require([r["pair"] for r in data] == list(range(1, size + 1)), "bad pair order")
    for k in ("input_sha256", "environment"):
        require(all(r[k] == data[0][k] for r in data), f"inconsistent {k}")
    policies = [check(row, repeat, case) for row in data]
    output = {
        "passed": sum(r["pass_gate"] for r in data),
        "distinct": len({r["trajectory"] for r in data}),
        "peak_weight": max(r["peak_weight"] for r in data),
        "peak_loss": max(r["peak_loss"] for r in data),
        "max_changed": max(s["changed"] for p in policies for s in p.values()),
    }
    # This panel studies numerical failures. Never rank speed after dropping failures.
    if panel == 70 or output["passed"] != size:
        output["first_bad"] = [r["first_bad"] for r in data]
        output["rust_minus_jax"] = policies
        return output
    for arm in ("rust", "jax"):
        output[arm] = times([r[arm + "_ns"] for r in data], case)
        output[arm]["rss_mib"] = median(r[arm + "_rss_kib"] for r in data) / 1024
    output["rust_over_jax"] = ratios(
        [r["rust_ns"] for r in data], [r["jax_ns"] for r in data]
    )
    return output


def panels(data):
    require({r["panel"] for r in data} == set(PANELS), "wrong panels")
    require(
        len({r["input_sha256"] for r in data if r["panel"] in (61, 65)}) == 1,
        "different Lake inputs",
    )
    return {
        panel: panel_result(panel, [r for r in data if r["panel"] == panel])
        for panel in PANELS
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=ARCHIVE)
    cli.add_argument(
        "--pairs", type=Path, help="review only this new Rust/JAX panel file"
    )
    args = cli.parse_args()
    folder = args.directory
    output = {}
    if not args.pairs:
        for name, size in (("pilot", 1), ("gradient", 12)):
            output[name] = gradient(rows(folder / f"{name}.jsonl"), size)
    output["panels"] = panels(rows(args.pairs or folder / "pairs.jsonl"))
    print(json.dumps(output, indent=2, allow_nan=False))
