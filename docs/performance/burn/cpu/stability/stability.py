"""Check the saved control trajectories and reproduce their paired analysis."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT / "bench/compare/training"), str(ROOT / "crates/device/bench")]

import control_config as cfg
from _regression.paired import apply_holm, interval, sign_probability

METRICS = ("mean", "start", "q_rmse")


def design():
    plan = json.loads((HERE / "manifest.json").read_text())
    seeds = plan["pilot"] + plan["seeds"]
    ids = [s for pair in seeds for s in pair]
    if (
        not plan["seeds"]
        or len(set(ids)) != len(ids)
        or any(len(p) != 2 for p in seeds)
    ):
        raise ValueError("missing or repeated seed pair")
    if (
        plan["horizon"] != 256
        or not plan["tasks"]
        or len(plan["tasks"]) != len(set(plan["tasks"]))
        or not plan["steps"]
        or plan["steps"] != sorted(set(plan["steps"]))
        or min(plan["steps"]) <= 0
    ):
        raise ValueError("missing design or incompatible policy horizon")
    return plan


def blocks(plan):
    # Use each replay and each weight vector once on either side.
    for label, pairs in (("pilot", plan["pilot"]), ("held", plan["seeds"])):
        for task in plan["tasks"]:
            for idx, pair in enumerate(pairs):
                yield [
                    (label, idx, task, d, w)
                    for d, w in itertools.product(pair, repeat=2)
                ]


def columns(plan):
    return ["set", "pair", "task", "data_seed", "model_seed"] + [
        f"{key}_{n}" for n in (0, *plan["steps"]) for key in (*METRICS, "policy")
    ]


def read_rows(plan, path):
    expected = {key for block in blocks(plan) for key in block}
    rows = {}
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != columns(plan):
            raise ValueError("unexpected trajectory columns")
        for item in reader:
            key = (
                item["set"],
                int(item["pair"]),
                item["task"],
                int(item["data_seed"]),
                int(item["model_seed"]),
            )
            if key not in expected or None in item or None in item.values():
                raise ValueError(f"duplicate or unexpected row {key}")
            expected.remove(key)
            for n in (0, *plan["steps"]):
                policy = item[f"policy_{n}"]
                if not policy.startswith("a") or not policy[1:].isdecimal():
                    raise ValueError(f"missing actions for {key}")
                for name in METRICS:
                    column = f"{name}_{n}"
                    value = float(item[column])
                    limit = plan["maximum"][key[2]].get(name)
                    if not math.isfinite(value) or (
                        value < 0 if limit is None else value > limit + 1e-8
                    ):
                        raise ValueError(f"invalid {column} for {key}")
                    item[column] = value
            rows[key] = item
    if expected:
        raise ValueError("incomplete experiment")
    return rows


def verify(plan, rows, program):
    """Replay the policy with unambiguous scores in the worker's own legal order."""
    count = 0
    for task in plan["tasks"]:
        request = {"task": task, "batch": 1, "steps": 1, "gamma": plan["gamma"]}
        with cfg.process([program.resolve(), json.dumps(request), "--serve"]) as worker:
            header = cfg.require_host_result(cfg.read(worker))
            cfg.check_build(header, "cpu", False)
            cfg.check_spec(header, request)
            problem = header["problem"]
            for key, item in rows.items():
                if key[2] != task:
                    continue
                for n in (0, *plan["steps"]):
                    actions = item[f"policy_{n}"][1:]
                    values = []
                    for s, chosen in zip(problem["live"], actions, strict=True):
                        legal = problem["legal"][s]
                        if int(chosen) not in legal:
                            raise ValueError(f"illegal choice in state {s} for {key}")
                        values.append([float(int(chosen) == a) for a in legal])
                    measured = cfg.call(worker, {"score": values})
                    # Synthetic scores cannot reproduce the original Q RMSE.
                    for metric in ("mean", "start"):
                        if not math.isclose(
                            measured[metric],
                            item[f"{metric}_{n}"],
                            rel_tol=0.0,
                            abs_tol=1e-8,
                        ):
                            raise ValueError(
                                f"{metric} mismatch for {key} after {n} updates"
                            )
                    count += 1
    return count


def describe(sample, metric, n, prev, limit):
    y0 = [r[f"{metric}_0"] for r in sample]
    y = [r[f"{metric}_{n}"] for r in sample]
    delta = [b - a for a, b in zip(y0, y, strict=True)]
    below = [r for r in sample if r[f"{metric}_{n}"] < r[f"{metric}_{prev}"]]
    return {
        "initial": statistics.fmean(y0),
        "final": statistics.fmean(y),
        "median": statistics.median(y),
        "below_initial": sum(d < 0 for d in delta),
        "equal_initial": delta.count(0),
        "below_previous": len(below),
        "below_previous_with_lower_rmse": sum(
            r[f"q_rmse_{n}"] < r[f"q_rmse_{prev}"] for r in below
        )
        if limit is not None
        else None,
        "gap_closed": statistics.fmean(delta) / (limit - statistics.fmean(y0))
        if limit is not None and limit > statistics.fmean(y0)
        else None,
        "at_maximum": sum(abs(limit - x) < 1e-8 for x in y)
        if limit is not None
        else None,
    }


def summaries(plan, rows):
    size = 2 * len(plan["tasks"]) * len(plan["steps"])
    table = []
    tests = {}
    for task in plan["tasks"]:
        cases = [
            [rows[key] for key in block]
            for block in blocks(plan)
            if block[0][0] == "held" and block[0][2] == task
        ]
        for prev, n in zip([0, *plan["steps"][:-1]], plan["steps"], strict=True):
            for metric in METRICS:
                limit = plan["maximum"][task].get(metric)
                row = {
                    "task": task,
                    "steps": n,
                    "metric": metric,
                    "pairs": len(cases),
                    "maximum": limit,
                }
                for name, positions in (("linked", (0, 3)), ("swapped", (1, 2))):
                    sample = [case[i] for case in cases for i in positions]
                    desc = describe(sample, metric, n, prev, limit)
                    row.update({f"{name}_{k}": v for k, v in desc.items()})
                effects = []
                for case in cases:
                    aa, ab, ba, bb = [r[f"{metric}_{n}"] for r in case]
                    effects.append(math.fsum([ab, ba, -aa, -bb]) / 2)
                pos = sum(x > 0 for x in effects)
                neg = sum(x < 0 for x in effects)
                row.update(
                    median_contrast=statistics.median(effects),
                    positive=pos,
                    negative=neg,
                    family_low=None,
                    family_high=None,
                    holm_p=None,
                )
                if metric != "q_rmse":
                    # Tied blocks remain in the denominator in both tails.
                    p = min(1.0, 2 * sign_probability(max(pos, neg), len(cases)))
                    tests[len(table)] = {"paired": {"return": {"p": p}}}
                    bounds = interval(effects, comparisons=size)
                    if bounds:
                        row["family_low"], row["family_high"] = bounds
                table.append(row)
    apply_holm(tests)
    for i, case in tests.items():
        table[i]["holm_p"] = case["paired"]["return"]["holm_p"]
    return table


def render(plan, rows):
    table = summaries(plan, rows)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow(
            {
                k: format(v, ".10g") if isinstance(v, float) else v
                for k, v in row.items()
            }
        )
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--program", type=Path, help="re-score actions with a CPU q_control executable"
    )
    parser.add_argument(
        "--input", type=Path, help="summarize a new trajectory CSV on stdout"
    )
    args = parser.parse_args()
    plan = design()
    path = args.input or HERE / "trajectories.csv"
    if (
        not args.input
        and hashlib.sha256(path.read_bytes()).hexdigest() != plan["trajectories_sha256"]
    ):
        parser.error("archived trajectories changed")
    rows = read_rows(plan, path)
    text = render(plan, rows)
    if args.program:
        count = verify(plan, rows, args.program)
        print(f"Verified {count} greedy policies", file=sys.stderr)
    if args.input:
        sys.stdout.write(text)
    elif text != (HERE / "summary.csv").read_text():
        parser.error("saved summary differs from trajectories")
    else:
        print(f"Verified {len(rows)} trajectories and the paired summary")


if __name__ == "__main__":
    main()
