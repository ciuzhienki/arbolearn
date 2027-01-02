"""Condense q_control --study output and verify the paired quality tables."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics as st
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {"lake": 44, "inventory": 55, "cliff": 148}
ARMS = ("double", "dqn", "returns", "sync", "repeat", "resample")
STEPS = (35, 128, 512)
SEEDS = {320900 + i: (320900 + i, 970900 + i) for i in range(16)}
EPS = 1e-9
PANEL_SHA256 = "6153e3b91a3cf3e9ea27cbc22331a57e864153cde781a6f2632cb9de978079b8"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def trajectories(path):
    data = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        spec, arm = row["spec"], row["arm"]
        key = spec["task"], spec["seed"], row["model_seed"], arm
        require(key not in data, f"duplicate trajectory {key}")
        require(
            spec
            == {
                "task": key[0],
                "seed": key[1],
                "batch": 17,
                "steps": 512,
                "hidden": 31,
                "gamma": 0.95,
                "rate": 0.004,
                "boundary": "fit",
                "engine": "burn",
                "inference": "resident",
                "sync": 1 if arm == "sync" else 8,
                "method": arm if arm in ("returns", "dqn") else "double",
            },
            f"unexpected training settings {key}",
        )
        for step, point in zip(STEPS, row["checkpoints"], strict=True):
            require(point["steps"] == step, f"wrong checkpoint {key}")
            for metric in ("mean", "start"):
                change = point["quality"][metric] - row["initial"][metric]
                effect = point[f"{metric}_effect"]
                require(abs(change - effect["change"]) < EPS, f"wrong delta {key}")
                negative = 0.0
                previous = -1
                for s, visits, loss in effect["losses"]:
                    require(
                        previous < s < len(row["policy"])
                        and row["policy"][s] != point["policy"][s]
                        and 0 < visits <= 20
                        and math.isfinite(loss)
                        and loss < 0,
                        f"invalid effect {key}",
                    )
                    previous = s
                    negative += loss
                require(negative <= change + EPS, f"incomplete losses {key}")
        data[key] = row
    return data


def panel(path):
    data = trajectories(path)
    expected = {
        (t, s, m, a) for t, s, a in product(TASKS, SEEDS, ARMS) for m in SEEDS[s]
    }
    require(expected == data.keys(), "missing or unexpected trajectory")
    for task, seed in product(TASKS, SEEDS):
        for model in SEEDS[seed]:
            key = task, seed, model
            trials = {a: data.pop((*key, a)) for a in ARMS}
            base = trials["double"]
            for arm, trial in trials.items():
                for field in ("initial", "policy"):
                    require(
                        trial[field] == base[field], f"initialization changed {key}"
                    )
                if arm in ("repeat", "resample"):
                    require(
                        trial["checkpoints"][0] == base["checkpoints"][0],
                        f"replay prefix changed {key}",
                    )
            if task == "cliff":
                require(
                    trials["repeat"]["checkpoints"]
                    == trials["resample"]["checkpoints"],
                    f"deterministic transitions changed {key}",
                )
            for i, point in enumerate(base["checkpoints"]):
                scores = {a: t["checkpoints"][i]["quality"] for a, t in trials.items()}
                scores["initial"] = base["initial"]
                for kind in ("observed_step", "true_step", "observed_optimal"):
                    scores[kind] = point[kind]
                actions = "".join("-" if a is None else str(a) for a in point["policy"])
                row = {
                    "task": task,
                    "seed": seed,
                    "model": model,
                    "step": point["steps"],
                    "policy": "a" + actions,
                    "ties": point["ties"],
                    "min_visits": point["min_visits"],
                }
                for name, quality in scores.items():
                    for metric in ("mean", "start", "q_rmse"):
                        if metric == "q_rmse" and name not in ("initial", "double"):
                            continue
                        value = quality[metric]
                        require(math.isfinite(value), f"nonfinite {name} {metric}")
                        row[f"{name}_{metric}"] = f"{value:.10f}".rstrip("0").rstrip(
                            "."
                        )
                yield row


def summarize(rows):
    # Average the two initialization contrasts within each replay before
    # estimating the standard error or counting signs across replay seeds.
    for task, count in TASKS.items():
        previous = {}
        for step in STEPS:
            group = {}
            for seed, models in SEEDS.items():
                for m in models:
                    row = next(rows)
                    key = (
                        row["task"],
                        int(row["step"]),
                        int(row["seed"]),
                        int(row["model"]),
                    )
                    require(key == (task, step, seed, m), f"unexpected panel row {key}")
                    require(
                        int(row["min_visits"]) == step * 17 // count, "replay coverage"
                    )
                    group[seed, m] = row
            for mode, ref in (
                ("double", "initial"),
                ("dqn", "double"),
                ("sync", "double"),
                ("returns", "double"),
                ("observed_step", "double"),
                ("true_step", "observed_step"),
                ("observed_optimal", "double"),
                ("resample", "repeat"),
                ("double", "resample"),
                ("double", "previous"),
            ):
                if step == 35 and ref in ("previous", "repeat", "resample"):
                    continue
                result = {
                    "task": task,
                    "step": step,
                    "candidate": mode,
                    "reference": ref,
                }
                for metric in ("mean", "start"):
                    paired, linked, independent = [], [], []
                    for seed, models in SEEDS.items():
                        delta = []
                        for m in models:
                            row = group[seed, m]
                            old = (
                                previous[seed, m]["double_" + metric]
                                if ref == "previous"
                                else row[ref + "_" + metric]
                            )
                            delta.append(float(row[mode + "_" + metric]) - float(old))
                        paired.append(st.mean(delta))
                        linked.append(delta[0])
                        independent.append(delta[1])
                    result[f"{metric}_linked"] = f"{st.mean(linked):.8g}"
                    result[f"{metric}_independent"] = f"{st.mean(independent):.8g}"
                    result[f"{metric}_delta"] = f"{st.mean(paired):.8g}"
                    result[f"{metric}_se"] = (
                        f"{st.stdev(paired) / math.sqrt(len(paired)):.8g}"
                    )
                    result[f"{metric}_wins"] = sum(v > EPS for v in paired)
                    result[f"{metric}_losses"] = sum(v < -EPS for v in paired)
                yield result
            previous = group
    require(next(rows, None) is None, "unexpected extra panel row")


def render(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", nargs="?", type=Path)
    cli.add_argument("--write", type=Path)
    args = cli.parse_args()
    if args.raw:
        rows = list(panel(args.raw))
        rows.sort(
            key=lambda r: (
                list(TASKS).index(r["task"]),
                r["step"],
                r["seed"],
                r["model"],
            )
        )
    else:
        path = HERE / "panel.csv"
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == PANEL_SHA256,
            "changed panel",
        )
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
    summary = list(summarize(iter(rows)))
    for name, data in (("panel", rows), ("contrasts", summary)):
        if args.write:
            args.write.mkdir(parents=True, exist_ok=True)
            (args.write / f"{name}.csv").write_bytes(render(data))
        else:
            require(
                (HERE / f"{name}.csv").read_bytes() == render(data),
                f"changed {name}.csv",
            )


if __name__ == "__main__":
    main()
