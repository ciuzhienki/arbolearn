"""Check a complete budget --continuation replay and print row- and time-matched comparisons."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

DATA = Path(__file__).resolve().parents[4] / "docs/performance/budget/data"
DRAWS = {"Lake": 704, "Cliff": 2368, "Contracts": 128}
TASKS = tuple(DRAWS)
ARMS = ("probe", "prefix", "full", "coin", "gate")
EPS = 1e-9  # Arithmetic audit only. All gate comparisons are strict.


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact(r):
    # At four visits the forced-chain critic weight is 3439/4000.
    # Recover the two signed count differences and compare integers.
    unit = 9 / 16
    x = round(r["u"] / unit)
    y = x + round(4000 * r["d"] / (561 * unit))
    require(abs(x) <= 16 and abs(y) <= 16, "impossible payment counts")
    require(abs(r["u"] - unit * x) <= EPS, "invalid initial lead")
    require(abs(r["d"] - unit * (y - x) * 561 / 4000) <= EPS, "invalid fitted drift")
    marker = x > 0 and 1439 * x + 561 * y < 0
    return int(y == x), int((y > x) != r["D"]), int(marker != r["root"])


def read(mode, path):
    root = mode == "root"
    arms = (*ARMS, "fold") if root else ARMS
    panels = (9123000, 9124000) if root else (9110000, 9111000)
    train = range(9120000, 9122048) if root else range(520000, 520127)
    grouped = defaultdict(list)
    changes = []
    with path.open(encoding="utf8") as file:
        for row in csv.DictReader(file):
            task = row.pop("task")
            r = {
                k: float(v)
                if k in ("u", "d", "l", "h", "q", "error", "proxy", "truth", "rate")
                else int(v)
                for k, v in row.items()
                if v
            }
            panel = r["panel"]
            key = task, panel, r["seed"]
            require(
                ("truth" in r) == bool(panel) and all(map(math.isfinite, r.values())),
                key,
            )
            require(r["rival"] != r["a32"] and 0 <= r["r32"] <= r["r128"] <= 128, key)
            require(
                r["error"] <= EPS
                and abs(math.fsum(r[k] for k in "udlh") - r["q"]) <= 2 * EPS,
                key,
            )
            r["cost"] = r["r128"] - r["r32"]
            r["switch"] = int(r["a32"] != r["a128"])
            require(r["switch"] or r["proxy"] == r.get("truth", 0) == 0, key)
            r["D"], r["L"] = int(r["d"] > 0), int(r["l"] > 0)
            r["fold"] = r["D"] + 2 * r["L"]
            r["root"] = int(r["u"] > 2 * max(0, r["q"]))
            r["changed"] = int(r["a8"] != r["a32"])
            r["cell"] = r[mode]
            if task == "Contracts":
                require(r["h"] == r["l"] == 0, key)
                r["tie"], r["sign_flip"], r["mark_flip"] = exact(r)
            for arm in arms:
                ns = [r[f"{arm}{i}"] for i in range(4)]
                live = panel or arm in ("probe", "fold")
                require(all(v > 0 if live else v == 0 for v in ns), key)
                r[arm + "_ns"] = median(ns)
            grouped[task, panel].append(r)
            if panel and r["switch"]:
                changes.append({"task": task, **r})
    require(
        set(grouped) == {(task, p) for task in TASKS for p in (0, *panels)},
        "incomplete panel set",
    )
    for (_, p), group in grouped.items():
        expected = range(p, p + 512) if p else train
        require(
            [r["seed"] for r in group] == list(expected),
            "missing, repeated or reordered roots",
        )
    # Replay every change, including both directions and ties. Measured times vary and are kept as evidence of the original run.
    with (DATA / f"continuation-{mode}.csv").open(encoding="utf8") as file:
        for current, prior in zip(changes, csv.DictReader(file), strict=True):
            for k, value in prior.items():
                if not k.endswith("_ns"):
                    require(
                        str(current[k]) == value, (current["task"], current["seed"], k)
                    )
    return grouped, panels, arms


def fit(group, field, omit=None):
    # Preserve the calibration sum order even for the leave-one-out check.
    total = 0.0
    gains = defaultdict(float)
    costs = defaultdict(int)
    for r in group:
        if r is not omit:
            z = r[field]
            total += r["proxy"]
            gains[z] += r["proxy"]
            costs[z] += r["cost"]
    work = sum(costs.values())
    buy = {z for z, x in gains.items() if work and x * work > total * costs[z]}
    rate = sum(costs[z] for z in buy) / work if work else 0
    return buy, rate


def paired(group, h, label):
    n = len(group)
    gain = math.fsum(r[label] for r in group)
    rows = sum(r["cost"] for r in group)
    kept = math.fsum(r[label] for r, d in zip(group, h, strict=True) if d)
    used = sum(r["cost"] for r, d in zip(group, h, strict=True) if d)
    require(rows > max(r["cost"] for r in group), "no work to match after a deletion")
    p = used / rows
    scores = [
        (d - p) * (r[label] - r["cost"] * gain / rows)
        for r, d in zip(group, h, strict=True)
    ]
    loo = min(
        (
            kept
            - d * r[label]
            - (used - d * r["cost"]) / (rows - r["cost"]) * (gain - r[label])
        )
        / (n - 1)
        for r, d in zip(group, h, strict=True)
    )
    return {
        "vs32": kept / n,
        "vs128": (kept - gain) / n,
        "p": p,
        "v": (kept - p * gain) / n,
        "se": stdev(scores) / math.sqrt(n),
        "min_loo": loo,
    }


def report(mode, path):
    groups, panels, arms = read(mode, path)
    for task in TASKS:
        train = groups[task, 0]
        buy, rate = fit(train, mode)
        # Dropping a zero gain cannot reorder the nonzero terms. Equal (cell, cost) deletions then require just one replay.
        changed = {}
        flips = []
        for r in train:
            key = (r["cell"], r["cost"]) if r["proxy"] == 0 else r["seed"]
            if key not in changed:
                changed[key] = fit(train, mode, r)[0] != buy
            if changed[key]:
                flips.append(r["seed"])
        mask = sum(1 << k for k in buy)
        for p in panels:
            g = groups[task, p]
            require(
                all(
                    r["mask"] == mask
                    and r["rate"] == rate
                    and r["gate"] == int(r["cell"] in buy)
                    for r in g
                ),
                "training mismatch",
            )
            info = {
                "mode": mode,
                "task": task,
                "panel": p,
                "mask": mask,
                "sensitive": " ".join(map(str, flips)),
                "calibration_rows": sum(r["r128"] for r in train),
                "verifier_draws": len(train) * DRAWS[task],
                "rows32": fmean(r["r32"] for r in g),
                "rows128": fmean(r["r128"] for r in g),
                "calibration_mark_flips": sum(r.get("mark_flip", 0) for r in train),
            }
            for k in ("tie", "sign_flip", "mark_flip"):
                info[k] = sum(r.get(k, 0) for r in g)
            marked = [r for r in g if r["root"]]
            info["marked"] = len(marked)
            info["hits"] = sum(r["switch"] for r in marked)
            info["to_rival"] = sum(r["a128"] == r["rival"] for r in marked)
            info["changes"] = sum(r["switch"] for r in g)
            a = info["hits"]
            b = info["changes"] - a
            m, n = len(marked), len(g) - len(marked)
            require(min(m, n) > 1, "missing contrast")
            info["min_rate_gap"] = min(
                (a - r["switch"] * r["root"]) / (m - r["root"])
                - (b - r["switch"] * (1 - r["root"])) / (n - 1 + r["root"])
                for r in g
            )
            for arm in arms:
                values = sorted(r[arm + "_ns"] for r in g)
                info[arm + "_ns"] = fmean(values)
                info[arm + "_p50"] = median(values)
                info[arm + "_p95"] = values[math.ceil(0.95 * len(g)) - 1]
            denom = info["full_ns"] - info["prefix_ns"]
            require(denom > 0, "invalid endpoint timing order")
            paid = max(0, min(1, (info["gate_ns"] - info["prefix_ns"]) / denom))
            policies = {
                "gate": [r["gate"] for r in g],
                "coin": [r["coin"] for r in g],
                "marked": [r["root"] for r in g],
            }
            for field in ("D", "L", "changed", "fold"):
                keep = fit(train, field)[0]
                policies[field] = [int(r[field] in keep) for r in g]
            for name, h in policies.items():
                values = paired(g, h, "truth")
                rows = fmean(
                    r["r32"] + d * r["cost"] for r, d in zip(g, h, strict=True)
                )
                time = (
                    values["vs32"] - paid * fmean(r["truth"] for r in g)
                    if name == "gate"
                    else None
                )
                yield {
                    **info,
                    "rule": name,
                    "continued": sum(h),
                    "rows": rows,
                    "proxy_v": paired(g, h, "proxy")["v"],
                    "time_v": time,
                    **values,
                }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fold", "root"))
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    table = list(report(args.mode, args.path))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
