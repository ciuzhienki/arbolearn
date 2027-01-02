"""Replay greedy policies and split finite-horizon return changes by action and reach."""

import csv
import math
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import fmean

STUDY = Path("docs/performance/burn/cpu/stability")
sys.path.insert(0, str(STUDY / "acceptance"))
from accept import SUPPORT, policy, step
from support import NOISE

PROBS = {
    "lake": (1 / 3,) * 3,
    "cliff": (1.0,),
    "inventory": (0.1, 0.25, 0.35, 0.2, 0.1),
}
HORIZON = 256
GAMMA = 0.95
TOL = 1e-8
MODES = ("mean", "start")


def read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def close(a, b):
    if not math.isclose(a, float(b), rel_tol=0, abs_tol=TOL):
        raise ValueError((a, b))


@cache
def model(task, states):
    """Legal transitions and optimal shortfalls with h steps remaining."""
    widths = {s: min(4, 12 - s) + 1 if task == "inventory" else 4 for s in states}
    edges = {}
    for s, width in widths.items():
        for a in range(width):
            edges[s, a] = [
                (p, *step(task, s, a, u))
                for p, u in zip(PROBS[task], NOISE[task], strict=True)
            ]
    value = dict.fromkeys(states, 0.0)
    gaps = []
    for _ in range(HORIZON):
        q = {
            key: sum(p * (r + GAMMA * value.get(j, 0.0)) for p, j, r in row)
            for key, row in edges.items()
        }
        value = {s: max(q[s, a] for a in range(n)) for s, n in widths.items()}
        gaps.append({k: value[k[0]] - x for k, x in q.items()})
    return edges, gaps[::-1], value


def follow(task, mode, choices, old, new):
    """Accumulate reward and both policies' shortfalls over visits under choices."""
    edges, gaps, value = model(task, tuple(old))
    start = SUPPORT[task][0]
    mass = dict.fromkeys(old, 1 / len(old)) if mode == "mean" else {start: 1.0}
    visits = dict.fromkeys(old, 0.0)
    total = left = right = 0.0
    for gap in gaps:
        after = defaultdict(float)
        for s, d in mass.items():
            visits[s] += d
            left += d * gap[s, old[s]]
            right += d * gap[s, new[s]]
            for p, j, reward in edges[s, choices[s]]:
                total += d * p * reward
                if j in old:
                    after[j] += GAMMA * d * p
        mass = after
    best = fmean(value.values()) if mode == "mean" else value[start]
    if choices == old:
        close(best - total, left)
    if choices == new:
        close(best - total, right)
    return total, visits, left, right


def analyze(task, old, new, mode, focus=None):
    # First index determines the visits, second index the chosen action.
    before, visits, oo, on = follow(task, mode, old, old, new)
    after, updates, no, nn = follow(task, mode, new, old, new)
    action = (oo - on + no - nn) / 2
    reach = (oo + on - no - nn) / 2
    close(action + reach, after - before)
    if focus is not None:
        changed = new | {focus: old[focus]}
        repaired = follow(task, mode, changed, old, new)[0]
        print(
            f"{task} {mode} state {focus} visits {visits[focus]:.6f} to "
            f"{updates[focus]:.6f} revert {repaired - after:+.6f}"
        )
    return before, after, action, reach


def gpu(archive):
    labels = read(Path(__file__).with_name("policies.csv"))
    rows = {(row["task"], row["seed"]): row for row in labels}
    if len(labels) != 12 or set(rows) != {
        (t, s) for t in SUPPORT for s in ("41", "9107", "9109", "9111")
    }:
        raise ValueError("unexpected policy grid")
    selected = defaultdict(list)
    profile = STUDY.parents[1] / "profiling"
    for panel, side in (("a16-workspace", "lt"), ("a16-pool", "spill")):
        for row in read(profile / panel / "quality.csv"):
            if side == "spill" and row["report"] != "pool-guard-spill-jax-standard":
                continue
            selected[row["task"], row["seed"]].append((side, row))
    if selected.keys() != rows.keys():
        raise ValueError("incomplete reports")
    ratios = []
    for key, data in rows.items():
        task, seed = key
        old, new = (policy(task, data[k]) for k in ("infer", "train"))
        if seed == "41":
            (pilot,) = (
                r
                for r in archive
                if r["task"] == task and r["data_seed"] == r["model_seed"] == seed
            )
            if (data["infer"], data["train"]) != (
                pilot["policy_0"],
                pilot["policy_35"],
            ):
                raise ValueError("pilot choices changed")
        focus = (
            {"inventory": 0, "lake": 8, "cliff": 13}[task]
            if seed == "41" or task == "inventory" and seed == "9111"
            else None
        )
        results = {mode: analyze(task, old, new, mode, focus) for mode in MODES}
        arms = Counter((side, r["peer"]) for side, r in selected[key])
        expected = [("lt", "jax"), ("lt", "baseline")]
        if seed == "41":
            expected.append(("spill", "jax"))
        if arms != Counter(expected):
            raise ValueError("unexpected repeated observations")
        for side, row in selected[key]:
            if row["workload_sha256"] != data["workload_sha256"]:
                raise ValueError("workload mismatch")
            for op in ("infer", "train"):
                gap, drift = float(data[op + "_gap"]), float(row[op + "_max_abs_q"])
                if int(row[op + "_disagreement_pairs"]) or not gap > 2 * drift >= 0:
                    raise ValueError("ambiguous actions")
                if drift:
                    ratios.append(gap / drift)
            for arm in (side, "peer"):
                if not float(row[arm + "_trained_q_rmse"]) < float(
                    row[arm + "_initial_q_rmse"]
                ):
                    raise ValueError("Q RMSE failed to decrease")
                for mode, (first, last, _, _) in results.items():
                    close(first, row[arm + "_initial_" + mode])
                    close(last, row[arm + "_trained_" + mode])
        print(task, seed, "flips", sum(old[s] != new[s] for s in old))
        for mode, (first, last, action, reach) in results.items():
            print(
                mode,
                "change, action, reach",
                *[round(x, 6) for x in (last - first, action, reach)],
            )
    print("minimum gap / positive peer error", min(ratios))


def held(archive):
    counts = Counter()
    seeds = Counter()
    for row in archive:
        if row["set"] != "held" or row["data_seed"] != row["model_seed"]:
            continue
        task = row["task"]
        seeds[task, row["data_seed"]] += 1
        if not float(row["q_rmse_35"]) < float(row["q_rmse_0"]):
            raise ValueError("unexpected held Q RMSE")
        old, new = (policy(task, row["policy_" + n]) for n in ("0", "35"))
        gaps = model(task, tuple(old))[1][0]
        better = fmean(gaps[s, old[s]] - gaps[s, new[s]] for s in old) > TOL
        for mode in MODES:
            first, last, action, _ = analyze(task, old, new, mode)
            close(first, row[mode + "_0"])
            close(last, row[mode + "_35"])
            if last < first - TOL:
                counts[mode, "loss"] += 1
                counts[mode, "positive action"] += int(action > TOL)
                counts[mode, "lower one-step regret"] += int(better)
    if sum(seeds.values()) != 96 or Counter(t for t, _ in seeds) != dict.fromkeys(
        SUPPORT, 32
    ):
        raise ValueError("incomplete held panel")
    print("held", dict(counts))


if __name__ == "__main__":
    trajectories = read(STUDY / "trajectories.csv")
    gpu(trajectories)
    held(trajectories)
