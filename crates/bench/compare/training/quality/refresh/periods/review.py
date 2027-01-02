"""Rebuild the three exact task models and score every archived training pair."""

import json
import lzma
import math
import re
import statistics
import struct
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from training.quality.cliff import cliff_step
from training.quality.refresh.periods.collect import CHECKS, PANELS, cases
from training.quality.refresh.review import evaluate, require

ARCHIVE = HERE / "runs.jsonl.xz"
START = {"cliff": 36, "lake": 0, "inventory": 6}
GAMMA = 0.95


def lake(state, action):
    y, x = divmod(state, 4)
    for direction in ((action - 1) % 4, action, (action + 1) % 4):
        dy, dx = ((0, -1), (1, 0), (0, 1), (-1, 0))[direction]
        dest = 4 * max(0, min(3, y + dy)) + max(0, min(3, x + dx))
        yield (1 / 3, dest, int(dest == 15))


def inventory(stock, order):
    ready = stock + order
    for demand, p in enumerate((0.1, 0.25, 0.35, 0.2, 0.1)):
        left = max(0, ready - demand)
        sold = ready - left
        costs = 55 * order + 15 * left + 30 * (demand - sold) + 20 * (order > 0)
        yield p, left, sold - costs / 100


def model(task):
    if task == "cliff":
        return [
            [[(1, *cliff_step(s, a))] for a in range(4)] if s < 37 else []
            for s in range(48)
        ]
    if task == "lake":
        return [
            [list(lake(s, a)) for a in range(4)] if c in "SF" else []
            for s, c in enumerate("SFFFFHFHFFFHHFFG")
        ]
    require(task == "inventory", "unknown task")
    return [[list(inventory(s, a)) for a in range(min(5, 13 - s))] for s in range(13)]


def backup(edges, values):
    return sum(p * (r + GAMMA * values[t]) for p, t, r in edges)


@cache
def oracle(task):
    edges = model(task)
    live = [s for s, menu in enumerate(edges) if menu]
    v = [0.0] * len(edges)
    for _ in range(2000):
        q = [[backup(action, v) for action in menu] for menu in edges]
        updated = [max(scores, default=0.0) for scores in q]
        if max(map(abs, (x - y for x, y in zip(v, updated, strict=True)))) < 1e-13:
            return edges, live, q
        v = updated
    raise ValueError("optimal values did not converge")


@cache
def score(task, actions):
    edges, live, _ = oracle(task)
    pi = [(s, edges[s][a]) for s, a in zip(live, actions, strict=True)]
    values = [0.0] * len(edges)
    for _ in range(256):
        updated = [0.0] * len(edges)
        for s, action in pi:
            updated[s] = backup(action, values)
        values = updated
    result = {
        "mean": statistics.fmean(values[s] for s in live),
        "start": values[START[task]],
    }
    if task == "cliff":
        check, goals = evaluate(actions)
        require(all(abs(values[s] - check[s]) < 1e-9 for s in live), "cliff return")
        result.update(reset_goal=int(goals[36]), other_goals=sum(goals[:36]) / 36)
    return result


def check_point(task, point, step, order):
    _, live, truth = oracle(task)
    require(point["step"] == step, "wrong update")
    actions, errors = [], []
    shifts, centered, regret = [], [], []
    for s, qs in zip(live, point["values"], strict=True):
        require(all(map(math.isfinite, qs)), "invalid Q")
        residuals = []
        for a, q in zip(order[s], qs, strict=True):
            require(
                q == struct.unpack("<f", struct.pack("<f", q))[0], "wrong precision"
            )
            residuals.append(q - truth[s][a])
        action = order[s][qs.index(max(qs))]
        actions.append(action)
        errors.extend(x**2 for x in residuals)
        if task == "cliff":
            # A common offset within a state leaves all action ranks unchanged.
            offset = statistics.fmean(residuals)
            shifts.append(offset**2)
            centered.extend((x - offset) ** 2 for x in residuals)
            regret.append(max(truth[s]) - truth[s][action])
    result = dict(
        score(task, tuple(actions)), q_rmse=math.sqrt(statistics.fmean(errors))
    )
    for name in ("start", "mean", "q_rmse"):
        require(abs(result[name] - point["quality"][name]) < 3e-9, f"invalid {name}")
    if task == "cliff":
        result.update(
            offset_mse=statistics.fmean(shifts),
            centered_mse=statistics.fmean(centered),
            regret=statistics.fmean(regret),
            suboptimal=sum(x > 1e-10 for x in regret),
        )
        require(
            abs(result["offset_mse"] + result["centered_mse"] - result["q_rmse"] ** 2)
            < 1e-9,
            "error decomposition",
        )
    return result


def check(row, case):
    spec, init = case
    require(row["spec"] == spec and row["model_seed"] == init, "wrong input")
    require(re.fullmatch("[a-f0-9]{64}", row["sha256"]), "bad trace digest")
    losses = row["losses"]
    require(
        len(losses) == 7 and all(x >= 0 and math.isfinite(x) for x in losses),
        "loss prefix",
    )
    task = spec["task"]
    edges, live, _ = oracle(task)
    require(row["live"] == live, "wrong live states")
    for order, menu in zip(row["legal"], edges, strict=True):
        require(sorted(order) == list(range(len(menu))), "wrong actions")
    require(len(row["omitted"]) == int(spec["sync"] == 7), "wrong fork count")
    return [
        check_point(task, point, step, row["legal"])
        for point, step in zip(row["observed"], CHECKS, strict=True)
    ]


def paired(first, second):
    require(first["legal"] == second["legal"], "legal order changed")
    require(first["observed"][0] == second["observed"][0], "different initial weights")
    require(
        struct.pack("<7f", *first["losses"]) == struct.pack("<7f", *second["losses"]),
        "training changed before the first copy",
    )
    require(first["omitted"] == [second["observed"][1]], "step 14 fork differs")


def groups(path=ARCHIVE):
    rows = defaultdict(list)
    seen = set()
    with lzma.open(path, "rt") as stream:
        previous = None
        for line, case in zip(stream, cases(), strict=True):
            row = json.loads(line)
            metrics = check(row, case)
            require(row["sha256"] not in seen, "duplicate trace")
            seen.add(row["sha256"])
            spec = case[0]
            if spec["sync"] == 7:
                previous = row, metrics
                continue
            first, baseline = previous
            paired(first, row)
            panel = next(p for p, _ in PANELS if 1 <= spec["seed"] - p <= 24)
            for name in metrics[-1]:
                for phase, indices in (("final", [-1]), ("shared", range(2, 6))):
                    pair = tuple(
                        statistics.fmean(fit[i][name] for i in indices)
                        for fit in (baseline, metrics)
                    )
                    for block in (str(panel + 1), "both"):
                        rows[spec["task"], spec["method"], phase, name, block].append(
                            pair
                        )
    require(len(seen) == 576, "missing fits")
    return rows


def main():
    print(
        "task\tmethod\tphase\tmetric\tpanel\tn\tperiod7\tperiod14\tdelta\tse\thigher\tties\tlower"
    )
    measured = groups()
    for key, data in sorted(measured.items()):
        n = len(data)
        require(n == (48 if key[-1] == "both" else 24), "wrong sample count")
        changes = [x - y for x, y in data]
        wins = sum(x > 1e-10 for x in changes)
        losses = sum(x < -1e-10 for x in changes)
        stats = (
            *map(statistics.fmean, zip(*data, strict=True)),
            statistics.fmean(changes),
            statistics.stdev(changes) / math.sqrt(n),
        )
        print(
            *key,
            n,
            *(f"{x:.9f}" for x in stats),
            wins,
            n - wins - losses,
            losses,
            sep="\t",
        )
    print("\nmethod\tpanel\tlower_error\talso_lower_mean\talso_lost_reset")
    for method in ("dqn", "double"):
        for block in [*(str(p + 1) for p, _ in PANELS), "both"]:
            error, returns, success = [
                measured["cliff", method, "final", metric, block]
                for metric in ("q_rmse", "mean", "reset_goal")
            ]
            subset = [
                (score, goal)
                for (a, b), score, goal in zip(error, returns, success, strict=True)
                if a < b - 1e-10
            ]
            print(
                method,
                block,
                len(subset),
                sum(a < b - 1e-10 for (a, b), _ in subset),
                sum(a < b for _, (a, b) in subset),
                sep="\t",
            )


if __name__ == "__main__":
    main()
