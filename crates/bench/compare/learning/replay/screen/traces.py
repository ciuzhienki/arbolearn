"""Build the exact-mean validation evidence for the original C/D panel."""

import json
import math
import struct
from fractions import Fraction as F
from pathlib import Path

if not __debug__:
    raise RuntimeError("Use assertions to check the raw records")

ARCHIVE = Path(__file__).resolve().parents[6] / "docs/performance/learning/replay"
TASKS = {"braking": (2, 3, 24), "cartpole": (4, 2, 500), "dispatch": (4, 4, 4)}
PANELS = {"pilot": range(1), "c": range(8), "d": range(8, 16)}
HEADER = [
    "panel",
    "task",
    "seed",
    "test",
    "validation",
    "id",
    "direct_reward",
    "direct_steps",
    "direct_success",
    "search_reward",
    "search_steps",
    "search_success",
    "model_steps",
    "leaf_rows",
    "task_lower",
    "task_upper",
    "lower",
    "upper",
    "pick",
]
SLACK = F(1, 2**20)


def outward(x, up):
    rounded = float(x)
    if (up and rounded < x) or (not up and rounded > x):
        return math.nextafter(rounded, math.inf if up else -math.inf)
    return rounded


def interval(low, high):
    assert low <= high
    return outward(low, False), outward(high, True)


def limits(task, initial):
    """Use only task parameters and the initial observation."""
    if task == "cartpole":
        return ((8.0, 500.0),) * 2
    if task == "dispatch":
        assert all(0.1 <= x <= 1.0 for x in initial)
        times = sorted(map(F, initial))

        def reward(order):
            return -sum((4 - i) * t for i, t in enumerate(order))

        return (-10.0, -1.0), interval(reward(reversed(times)), reward(times))
    assert task == "braking"
    position, v = map(F, initial)
    x = abs(position)
    assert F(".4") - SLACK <= x <= F("1.2") + SLACK and abs(v) <= F(".375") + SLACK
    speed = (-v if position > 0 else v) * F(".4")
    displacement = F(0)
    best = x - F(".96")
    for n in range(1, 25):
        cap = F(".12") + displacement
        if cap >= x - F(".13") - SLACK:
            best = max(best, min(x, cap) + F("1.2") - n * F(".04"))
        speed = F(".75") * speed + F(".12")
        displacement += speed
    low, high = F("-3.64") - SLACK, F("2.2") + SLACK
    return interval(low, high), interval(
        max(x - F("4.04") - SLACK, low), min(best + SLACK, high)
    )


def rounded(values):
    return float(sum(map(F, values)) / 32)


def check_row(task, d, search):
    dim, actions, horizon = TASKS[task]
    assert len(d["initial"]) == dim
    assert all(struct.unpack("f", struct.pack("f", x))[0] == x for x in d["initial"])
    assert 1 <= d["steps"] == len(d["actions"]) <= horizon
    assert all(0 <= x < actions for x in d["actions"])
    assert math.isfinite(d["reward"]) and isinstance(d["success"], bool)
    assert d["end"] in ("Truncated", "Terminated")
    if d["end"] == "Truncated":
        assert d["steps"] == horizon
    edges = 10 if task == "dispatch" else actions * d["steps"]
    assert d["edges"] == (edges if search else 0)
    assert 0 <= d["leaves"] <= d["edges"]
    if task == "dispatch":
        assert d["end"] == "Terminated" and sorted(d["actions"]) == list(range(4))
        assert d["leaves"] == (9 if search else 0)
        durations = d["initial"]
        assert (
            -sum((4 - i) * durations[a] for i, a in enumerate(d["actions"]))
            == d["reward"]
        )
        assert d["success"] == (d["reward"] == limits(task, durations)[1][1])
    elif task == "cartpole":
        assert d["steps"] == d["reward"] and d["success"] == (d["end"] == "Truncated")
        assert max(map(abs, d["initial"])) <= 0.05000001
    else:
        assert d["success"] == (d["end"] == "Terminated" and d["reward"] > 0)


def rows(record, width, reference):
    task = record["task"]
    a, b = width["direct"], width["search"]
    assert len(a) == len(b) == 32
    means = [rounded(q["reward"] for q in data) for data in (a, b)]
    assert means == width["means"]
    assert width["pick"] == int(means[1] > means[0])
    if reference is not None:
        assert width["pick"] == reference["pick"]
        assert [
            (mu, sum(q["steps"] for q in group))
            for mu, group in zip(means, (a, b), strict=True)
        ] == list(map(tuple, reference["valid"]))
        assert [sum(x[k] for x in b) for k in ("edges", "leaves")] == reference[
            "charge"
        ]
    for i, (direct, search) in enumerate(zip(a, b, strict=True)):
        assert direct["initial"] == search["initial"]
        check_row(task, direct, False)
        check_row(task, search, True)
        (lo, hi), (low, high) = limits(task, direct["initial"])
        for x in direct, search:
            assert lo <= low <= x["reward"] <= high <= hi
        common = [record[k] for k in ("panel", "task", "seed", "test", "validation")]
        observations = [
            y
            for x in (direct, search)
            for y in (x["reward"], x["steps"], int(x["success"]))
        ]
        yield [
            *common,
            i,
            *observations,
            search["edges"],
            search["leaves"],
            lo,
            hi,
            low,
            high,
            width["pick"],
        ]


ARMS = ("direct", "search")
MODES = ("wide", "single", "explicit-wide", "explicit-single")
META = ("panel", "task", "i", "seed", "test", "validation")
FIELDS = ("reward", "steps", "end", "success", "edges", "leaves")


def flatten(record):
    return list(record["widths"]) + list(record["explicit"])


def compact(record):
    """Retain a complete wide panel and lossless per-episode replacements."""
    data = {k: record[k] for k in META}
    base, *others = flatten(record)
    data["initial"] = [x["initial"] for x in base["direct"]]
    data["totals"] = [[x["means"], x["pick"]] for x in (base, *others)]

    def episode(e):
        return [*(e[k] for k in FIELDS), "".join(map(str, e["actions"]))]

    for arm in ARMS:
        data[arm] = [episode(e) for e in base[arm]]
    data["changes"] = [
        [mode, arm, i, episode(e)]
        for mode, trial in zip(MODES[1:], others, strict=True)
        for arm in ARMS
        for i, e in enumerate(trial[arm])
        if e != base[arm][i]
    ]
    data["probes"] = record["probes"]
    return data


def expand(data):
    meta = {k: data[k] for k in META}
    trials = {}
    for mode, (means, pick) in zip(MODES, data["totals"], strict=True):
        trials[mode] = {
            "width": 32 if mode.endswith("wide") else 1,
            "means": means,
            "pick": pick,
            **{arm: list(data[arm]) for arm in ARMS},
        }
    for mode, arm, i, replacement in data["changes"]:
        trials[mode][arm][i] = replacement
    for trial in trials.values():
        for arm in ARMS:
            trial[arm] = [
                {
                    "initial": obs,
                    "actions": list(map(int, row[-1])),
                    **dict(zip(FIELDS, row[:-1], strict=True)),
                }
                for obs, row in zip(data["initial"], trial[arm], strict=True)
            ]
    panels = list(trials.values())
    return dict(meta, widths=panels[:2], explicit=panels[2:], probes=data["probes"])


def collect(directory):
    for panel, indices in PANELS.items():
        samples = []
        with (directory / (panel + ".log")).open() as fp:
            for text in fp:
                if text.startswith("SCREEN "):
                    samples.append(dict(json.loads(text[7:]), probes=[]))
                elif text.startswith("WIDTH "):
                    probe = json.loads(text[6:])
                    last = samples[-1]
                    assert all(probe[k] == last[k] for k in ("panel", "task", "seed"))
                    last["probes"].append(probe["case"])
        assert len(samples) == 3 * len(indices)
        for sample in samples:
            data = compact(sample)
            assert expand(data) == sample
            yield json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n"


def records(path):
    with path.open() as fp:
        for panel, indices in PANELS.items():
            source = (ARCHIVE / f"step-{panel}.jsonl").read_text().splitlines()
            assert len(source) == 3 * len(indices)
            keys = set()
            for text in source:
                prior = json.loads(text)
                raw = json.loads(next(fp))
                r = expand(raw)
                assert compact(r) == raw
                assert all(r[k] == prior[k] for k in META[:-1])
                assert r["validation"] == r["test"] + 1009
                keys.add((r["task"], r["i"]))
                yield r, prior
            assert keys == {(t, i) for i in indices for t in TASKS}
        assert next(fp, None) is None
