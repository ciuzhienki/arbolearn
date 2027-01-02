"""Validate registered fit families before computing contrasts."""

import json
import math
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError("Keep Python assertions enabled for record checks")
ROOT = Path(__file__).resolve().parents[5] / "docs/performance/learning/replay"
ARCHIVE = ROOT.parent / "braking/records.jsonl"

TASKS = {"braking": (24, 195), "cartpole": (500, 226), "dispatch": (4, 292)}
NAMES = (
    "quarter",
    "half",
    "flat",
    "average",
    "fixed",
    "hold",
    "rate",
    "soft",
    "uniform",
)


def check_fit(row, panel, i):
    seed, test = (
        (31, 913) if panel == "pilot" else (8710307 + 113 * i, 14370001 + 13001 * i)
    )
    task = row["task"]
    cap, size = TASKS[task]
    assert (row["panel"], row["i"], row["seed"], row["test"]) == (panel, i, seed, test)
    assert row["weights"] == {"count": 8, "parameters": size}
    assert set(row["scores"]) == set(NAMES)
    values = row["valid"]
    assert len(values) == len(row["valid_steps"]) == 4 and all(
        map(math.isfinite, values)
    )
    assert all(32 <= n <= 32 * cap for n in row["valid_steps"])
    assert row["early"] == (0 if values[0] >= values[1] else row["post"])
    for method, candidates in {
        "post": [0, 1, 2],
        "pair": [1, 2],
        "export": [2, 3],
    }.items():
        assert row[method] == max(candidates, key=values.__getitem__)
    scores = row["scores"]
    for stage in scores.values():
        assert len(stage["failed"]) <= 128 and 0 <= stage["timeouts"] <= 128
        assert stage["failed"] == sorted(set(stage["failed"]))
        assert all(0 <= n < 128 for n in stage["failed"])
        assert math.isfinite(stage["reward"]) and 128 <= stage["steps"] <= cap * 128
        if task == "braking":
            assert stage["timeouts"] <= len(stage["failed"])
        if task == "dispatch":
            assert stage["timeouts"] == 0 and stage["steps"] == 512
        if task == "cartpole":
            assert (
                stage["timeouts"] == 128 - len(stage["failed"])
                and stage["steps"] == 128 * stage["reward"]
            )
        data = stage["residual"]
        assert (
            data["count"] == scores["flat"]["residual"]["count"]
            and sum(data["count"]) == 4096
        )
        for n, s, x in zip(data["count"], data["sum"], data["sq"], strict=True):
            assert math.isfinite(s) and math.isfinite(x) and n >= 0 and x >= 0
            assert s * s <= x * n + 1e-7
    if task != "braking":
        assert row["diagnosis"] is None
        return
    if panel == "pilot":
        archived = json.loads(ARCHIVE.read_text().splitlines()[0])
        for label, target in zip(NAMES[:3], archived["test"], strict=True):
            assert all(scores[label][k] == v for k, v in target.items()), label
        assert row["valid"][:3] == archived["validation"][0]["mean"]
    diag = row["diagnosis"]
    assert diag["trace_steps"] == scores["flat"]["steps"]
    lost = set(scores["flat"]["failed"]) - set(scores["half"]["failed"])
    assert sorted(lost) == [case["i"] for case in diag["cases"]]
    calls = predictions = 0
    for case in diag["cases"]:
        actions = case["actions"]
        assert 0 < len(actions) <= 24 and all(k in (0, 1, 2) for k in actions)
        op, bar = case["op"], case["barrier"]
        calls += case["solver_steps"]
        if bar is None:
            assert case["solver_steps"] == 100_000
        else:
            assert (
                bar["action"] == actions[bar["t"]]
                and bar["action"] not in bar["feasible"]
                and bar["feasible"]
            )
        if op is None:
            calls += 3 * len(actions)
            continue
        if bar is not None:
            assert op["t"] <= bar["t"]
        assert op["action"] == actions[op["t"]] and op["action"] not in dict(
            op["stops"]
        )
        assert op["stop_reward"] == max(dict(op["stops"]).values())
        assert op["stop_reward"] == dict(op["stops"])[op["stop"]]
        assert set(op["q"]) == set(NAMES)
        for data in op["q"].values():
            assert len(data) == 3 and all(map(math.isfinite, data))
        assert all(
            math.isfinite(op[k])
            for k in ("stop_reward", "target", "observed", "discounted")
        )
        assert all(
            0 <= action < 3 and math.isfinite(value) for action, value in op["stops"]
        )
        flat = op["q"]["flat"]
        assert max(flat) - flat[op["action"]] < 1e-5
        calls += 3 * (op["t"] + 1) + 1
        predictions += len(NAMES) + 1
    assert diag["extra_sim"] == calls
    assert diag["extra_q"] == predictions


def read_fit(panel):
    path = ROOT / f"fit-{panel}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    indices = {"pilot": range(1), "a": range(8), "b": range(8, 16)}[panel]
    assert len(records) == len(TASKS) * len(indices)
    for task in TASKS:
        block = [r for r in records if r["task"] == task]
        for i, row in zip(indices, block, strict=True):
            check_fit(row, panel, i)
    return records


ARMS = {"braking": (3, 24), "cartpole": (2, 500), "dispatch": (4, 4)}
SEEDS = {"pilot": range(1), "c": range(8), "d": range(8, 16)}
MODES = ("direct", "once", "full", "shadow", "chosen")


def arm(row, mode):
    return 2 * row["pick"] if mode == "chosen" else MODES.index(mode)


def legal_edges(task, n):
    width, _ = ARMS[task]
    return n * (9 - n) // 2 if task == "dispatch" else width * n


def check_step(row, panel, i):
    task = row["task"]
    width, limit = ARMS[task]
    seed, test = (
        (31, 913) if panel == "pilot" else (9451701 + 113 * i, 17378011 + 13001 * i)
    )
    assert (row["panel"], row["i"], row["seed"], row["test"]) == (panel, i, seed, test)
    vals = row["valid"]
    assert len(vals) == 2 and all(
        math.isfinite(v) and 32 <= n <= limit * 32 for v, n in vals
    )
    assert row["pick"] == int(vals[1][0] > vals[0][0])
    edges, leaves = row["charge"]
    assert 0 <= leaves <= edges
    if task == "dispatch":
        assert (edges, leaves) == (320, 288)
    else:
        assert edges == width * vals[1][1]
    assert len(row["trials"]) == 128
    for first, arms in row["trials"]:
        direct, once, full, shadow = arms
        assert direct[:3] == shadow[:3]
        assert direct[3:] == once[3:]
        if first is None:
            assert direct == once == full == shadow and direct[5:] == [0, 0]
            prefix = direct[2]
        else:
            t, a, b, qa, pb, ta, tb = first
            assert 0 <= a < width and 0 <= b < width and a != b
            assert all(math.isfinite(x) and x >= 0 for x in (qa, pb))
            assert direct[5:] == [1, int(tb and not ta)]
            assert 0 <= t < min(arm[2] for arm in arms)
            prefix = t + 1
        for k, (reward, success, steps, calls, infer, changes, closed) in enumerate(
            arms
        ):
            assert math.isfinite(reward) and isinstance(success, bool)
            assert 1 <= steps <= limit and 0 <= closed <= changes <= steps
            assert 0 <= infer <= calls and calls == legal_edges(
                task, prefix if k < 2 else steps
            )
            if task == "dispatch":
                assert steps == 4 and infer == calls - int(calls == 10)
            if task == "cartpole":
                assert reward == steps and (not success or steps == 500)
    for trial, check in row.get("scalar_audit", []):
        assert 0 <= trial < len(row["trials"])
        event = row["trials"][trial][0]
        assert len(check) == 4 and event == check[0] and any(x != event for x in check)
        for x in check:
            assert x[:3] == event[:3] and x[5:] == event[5:]
            assert all(math.isfinite(margin) and margin >= 0.0 for margin in x[3:5])
    if panel == "pilot":
        data = [
            json.loads(x) for x in (ROOT / "fit-pilot.jsonl").read_text().splitlines()
        ]
        witness = next(item for item in data if item["task"] == task)
        old = witness["scores"]["flat"]
        paths = [trial[1][0] for trial in row["trials"]]
        assert vals[0] == [witness["valid"][2], witness["valid_steps"][2]]
        assert math.isclose(
            mean(v[0] for v in paths), old["reward"], rel_tol=0, abs_tol=1e-12
        )
        assert old["steps"] == sum(v[2] for v in paths)
        assert old["failed"] == [i for i, v in enumerate(paths) if not v[1]]


def read_step(panel):
    data = [
        json.loads(x) for x in (ROOT / f"step-{panel}.jsonl").read_text().splitlines()
    ]
    assert len(data) == len(SEEDS[panel]) * 3
    for task in ARMS:
        for i, row in zip(
            SEEDS[panel], (r for r in data if r["task"] == task), strict=True
        ):
            check_step(row, panel, i)
    return data


def boundaries(rows):
    labels = [
        json.loads(x) for x in (ROOT / "boundaries.jsonl").read_text().splitlines()
    ]
    poles = [r for r in rows if r["task"] == "cartpole"]
    result = {}
    for row, data in zip(poles, labels, strict=True):
        for key in ("seed", "panel", "i"):
            assert data[key] == row[key]
        counts = data["counts"]
        assert len(counts) == 4 and counts[0] == counts[3]
        for k, values in enumerate(counts):
            assert len(values) == 5 and all(
                isinstance(v, int) and v >= 0 for v in values
            )
            assert sum(values) == 128 and values[0] == sum(
                m[k][1] for _, m in row["trials"]
            )
        result[row["seed"]] = counts
    return result
