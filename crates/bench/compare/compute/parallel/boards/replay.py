"""Recover all inputs and replay every served action without an engine."""

import csv
import gzip
import json
from collections import defaultdict
from itertools import pairwise
from math import isfinite
from statistics import fmean

from calibrate import choose
from plans import GAMES, TURNS, Job, K, Tape, at, legal, schedule
from positions import MODEL, PASS, P, Q, continuation, encode, expect, factor, signed
from screen import WARM, bound
from verify import verify_history


def integer(x):
    return type(x) is int and x >= 0


def state(white, p):
    expect(type(white) is int and abs(white) <= Q, "White score")
    expect(len(p) == PASS + 1 and all(integer(x) and x <= P for x in p), "root prior")
    expect(p[PASS] and abs(sum(p) - P) <= P // 10000, "root normalization")


def histories(rows, key):
    snapshots = {}
    plays = [() for _ in range(GAMES)]
    masks = [[] for _ in range(GAMES)]
    for turn in range(TURNS[-1] + 2):
        for game in range(GAMES):
            final = at(len(TURNS) - 1, game)
            if turn > final:
                continue
            g, t, white, p, action = next(rows)
            expect((g, t) == (game, turn), "game frame")
            state(white, p)
            masks[g].append(legal(p))
            if t - g % 2 in TURNS:
                snapshots[g, t] = plays[g], white, p
            if turn == final:
                expect(action is None, "extra move")
            else:
                expect(action == continuation(key, g, t, p), "policy draw")
                plays[g] += (action,)
    expect(next(rows, False) is False, "extra history")
    for g in range(GAMES):
        verify_history(plays[g], masks[g])
    expect(len(set(plays)) == GAMES, "duplicate whole history")
    return snapshots


def linear_draw(rng, weights):
    z = rng.randrange(sum(weights))
    for i, length in enumerate(weights):
        if z < length:
            return i, z
        z -= length
    raise ValueError("integer selector")


def tickets(key, policy, job):
    """Walk ticket intervals without bisecting. Read each hidden score only after planning."""
    order = legal(policy)
    prices = [policy[i] for i in order]
    rng = Tape(key, "tickets", job["game"], job["turn"])
    low, high = factor(-Q, 1), factor(Q, 1)
    upper = [p * high for p in prices]
    tapes = []
    needs = set()
    for _ in range(K):
        row = []
        while True:
            i, remainder = linear_draw(rng, upper)
            row.append(order[i])
            needs.add(order[i])
            if remainder < low * prices[i]:
                break
        tapes.append(row)
    expect(job["ids"] == sorted(needs), "paid tickets")
    value = dict(zip(job["ids"], job["q"], strict=True))
    picked = []
    for row in tapes:
        winner = row[-1]
        for action in row[:-1]:
            height = rng.randrange(policy[action] * (high - low))
            if height < policy[action] * (factor(value[action], 1) - low):
                winner = action
                break
        picked.append([winner, value[winner]])
    expect(picked == job["winners"], "ticket winners")
    expect(sum(map(len, tapes)) == job["tickets"], "ticket work")


def verify_job(key, arm, game, moves, p, job):
    expect(job["game"] == game and job["turn"] == len(moves), "root order")
    expect(all(type(q) is int and abs(q) <= Q for q in job["q"]), "signed score")
    plan = Job(key, arm, game, moves, p)
    ids = [plan.actions[i] for i in plan.needs]
    expect(ids == job["ids"], "paid set")
    replies = [(signed(q, len(moves)), ()) for q in job["q"]]
    expect(encode(job) == encode(plan.finish(replies)), "packet replay")
    if arm == "tickets":
        tickets(key, p, job)


def delivery(rows, snapshots, key):
    calls = []
    dense = {}
    singles = {}
    last = 0
    for phase, games, arm in schedule():
        row = next(rows)
        expect((row["phase"], row["arm"]) == (phase, arm), "service order")
        times = row["times"]
        expect(len(times) == 5 and all(map(integer, times)), "timers")
        expect(times[0] >= last and all(x < y for x, y in pairwise(times)), "clock")
        last = times[-1]
        for g, (white, p), job in zip(games, row["roots"], row["jobs"], strict=True):
            moves, _, original = snapshots[g, at(phase, g)]
            state(white, p)
            expect(legal(p) == legal(original), "legal mask changed")
            verify_job(key, arm, g, moves, p, job)
            if len(games) == 1:
                singles[arm, g, phase] = job
                if arm == "dense":
                    dense[g, phase] = p, dict(zip(job["ids"], job["q"], strict=True))
        calls.append(row)
    expect(next(rows, False) is False, "extra service packet")
    for row in calls:
        phase = row["phase"]
        for (white, p), job in zip(row["roots"], row["jobs"], strict=True):
            g = job["game"]
            old = snapshots[g, job["turn"]]
            _, ref = dense[g, phase]
            q = [ref[i] for i in job["ids"]]
            same = singles[row["arm"], g, phase]
            wanted = p, white
            job["root_changed"] = int(wanted != (old[2], old[1]))
            job["prior_error"] = max(abs(x - y) for x, y in zip(p, old[2], strict=True))
            job["white_error"] = abs(old[1] - white)
            drift = [abs(a - b) for a, b in zip(q, job["q"], strict=True)]
            job["score_error"] = max(drift)
            job["changed_scores"] = sum(x > 0 for x in drift)
            job["set_changed"] = int(job["ids"] != same["ids"])
            job["changes"] = sum(
                a != b for a, b in zip(job["winners"], same["winners"], strict=True)
            )
    return calls, dense


class Ledger:
    def __init__(self, info):
        self.waves = iter(info["waves"])
        self.count = 0

    def read(self, n, policy, upper=None):
        wave = next(self.waves)
        expect(wave["count"] == n and wave["first"] == self.count, "row ids")
        expect(wave["policy"] is policy, "wave type")
        expect(
            all(integer(v) and v > 0 for v in (wave["received"], wave["encoded"])),
            "traffic",
        )
        costs = wave["prepare_ns"], wave["response_ns"]
        expect(all(integer(v) and v > 0 for v in costs), "inference timer")
        if upper is not None:
            expect(sum(costs) <= upper, "timer nesting")
        self.count += n


def accounting(meta, key, calls):
    digest = bound(key)
    info = meta["info"]
    expect(info["binding"] == list(digest) and info["model"] == MODEL, "identity")
    expect(
        len(bytes.fromhex(info["binary"])) == 32
        and len(set(info["cores"])) == 3
        and info["nice"] == 15,
        "engine",
    )
    profile = meta["profile"]
    expect(
        profile["binary"] == info["binary"] and profile["model"] == MODEL,
        "calibration identity",
    )
    expect(tuple(profile["chosen"]) == choose(profile["samples"]), "calibration order")
    expect(
        [item[0] for item in meta["control"]] == profile["scores"],
        "preflight disagreement",
    )
    expect(len(bytes.fromhex(profile["tuner"])) == 32 and profile["gpu"], "tuning data")
    expect(
        len(meta["engine_cpu"]) == 2
        and all(isfinite(t) and t >= 0 for t in meta["engine_cpu"]),
        "CPU time",
    )
    expect(len(meta["utc"]) == 2 and meta["utc"][1] > meta["utc"][0], "epoch")
    for name in ("parent", "children"):
        cpu = meta[name]
        expect(
            len(cpu) == 3 and all(isfinite(x) and x >= 0 for x in cpu), "resource use"
        )
    budget = meta["end"] - meta["start"]
    expect(budget >= meta["generation_ns"] + meta["service_ns"] > 0, "session time")
    expect(meta["start"] + meta["generation_ns"] < calls[0]["times"][0], "preparation")
    expect(calls[-1]["times"][-1] <= meta["end"], "completion")
    expect(
        meta["service_ns"] >= calls[-1]["times"][-1] - calls[0]["times"][0],
        "service time",
    )
    ledger = Ledger(meta)
    expect(len(meta["control"]) == len(WARM), "control inputs")
    for white, p in meta["control"]:
        state(white, p)
    ledger.read(len(WARM), True)
    ledger.read(32 * len(WARM), True)
    for turn in range(TURNS[-1] + 2):
        ledger.read(sum(turn <= at(len(TURNS) - 1, g) for g in range(GAMES)), True)
    for row in calls:
        start, root, _, inputs, _ = row["times"]
        ledger.read(len(row["jobs"]), True, root - start)
        ledger.read(
            sum(len(t["ids"]) for t in row["jobs"]), False, inputs - row["times"][2]
        )
    expect(next(ledger.waves, None) is None, "extra wave")
    net = meta["network"]
    expect(
        ledger.count * 2 == net["rows"] and 0 < net["batches"] <= net["rows"],
        "neural work",
    )
    return ledger.count


def device(path):
    names = ("gpu", "memory_mib", "watts", "celsius")
    parts = defaultdict(list)
    drivers = set()
    raw = path.read_bytes()
    head, _, end = raw.rpartition(b"\n")
    count = 0
    for _, utilization, memory, power, temp, driver in csv.reader(
        head.decode().splitlines()
    ):
        count += 1
        drivers.add(driver.strip())
        for key, val in zip(names, (utilization, memory, power, temp), strict=True):
            if val.strip() in ("[N/A]", "N/A", "[Not Supported]"):
                continue
            x = float(val)
            expect(
                isfinite(x) and x >= 0 and (key != "gpu" or x <= 100), "telemetry value"
            )
            parts[key].append(x)
    expect(len(drivers) == 1 and count > 0, "sensor")
    result = {"samples": count, "driver": drivers.pop(), "dropped_tail": int(bool(end))}
    for key in names:
        series = parts[key]
        result[key + "_missing"] = count - len(series)
        result[key + "_mean"] = fmean(series) if series else "NA"
        result[key + "_peak"] = max(series) if series else "NA"
    return result


def read(records, key):
    expect(
        {p.name for p in records.iterdir()}
        == {"session.json", "device.csv", "games.jsonl.gz", "calls.jsonl.gz"},
        "missing or unexpected records",
    )
    with gzip.open(records / "games.jsonl.gz") as stream:
        snapshots = histories(map(json.loads, stream), key)
    with gzip.open(records / "calls.jsonl.gz") as stream:
        calls, dense = delivery(map(json.loads, stream), snapshots, key)
    meta = json.loads((records / "session.json").read_bytes())
    count = accounting(meta, key, calls)
    return calls, dense, meta, count, device(records / "device.csv")
