"""Check the request stream before comparing any clocks."""

import gzip
import json
import math
from itertools import zip_longest

import order
import study as s
import transition
from study import require

WIDTHS = {
    "action": 1,
    "visits": 65,
    "value": 2,
    "improved": 65,
    "policy_value": 2,
    "qvalues": 130,
}
LOG = ("trace", "logical", "terminal", "padding")
REALS = ("value", "improved", "policy_value", "qvalues")


def natural(x):
    return type(x) is int and x >= 0


def ready(obj):
    require(
        set(obj) == {"type", "math", "roots", "load_ns", "setup_ns", "plans"}
        and obj["type"] == "READY"
        and obj["math"] == "winograd"
        and obj["roots"] == order.LIMIT,
        "wrong engine or shape",
    )
    fields = {
        "n",
        "predict_ns",
        "prepare_ns",
        "capture_ns",
        "eager_bytes",
        "inference_bytes",
    }
    for n, plan in zip(order.SHAPES, obj["plans"], strict=True):
        require(
            set(plan) == fields
            and all(natural(x) and x for x in plan.values())
            and plan["n"] == n,
            "invalid inference setup",
        )
    cost = sum(
        p[k] for p in obj["plans"] for k in ("predict_ns", "prepare_ns", "capture_ns")
    )
    require(
        natural(obj["load_ns"])
        and obj["load_ns"]
        and natural(obj["setup_ns"])
        and obj["setup_ns"] >= obj["load_ns"] + cost,
        "setup time",
    )
    return obj


def columns(row, i):
    return {k: row[k][width * i : width * (i + 1)] for k, width in WIDTHS.items()}


def check_columns(row, labels):
    n = row["n"]
    for name, width in WIDTHS.items():
        values = row[name]
        require(type(values) is list and len(values) == width * n, "wrong output size")
        if name in REALS:
            require(
                all(type(x) is float and math.isfinite(x) for x in values),
                "nonfinite result",
            )
        else:
            require(all(natural(x) for x in values), "invalid discrete entries")
    for i in range(n):
        legal = labels[row["start"] + i]
        out = columns(row, i)
        probs = out["improved"]
        require(
            out["action"][0] in legal
            and sum(out["visits"]) == row["budget"]
            and out["visits"][out["action"][0]] == max(out["visits"])
            and min(probs) >= 0
            and abs(math.fsum(probs) - 1) <= 1e-4,
            "action, budget or distribution",
        )
        require(
            all(
                a in legal or (not count and not prob)
                for a, (count, prob) in enumerate(
                    zip(out["visits"], probs, strict=True)
                )
            ),
            "illegal activity",
        )


def replay(row, boards):
    waves = row["trace"]
    n = row["n"]
    require(
        type(waves) is list
        and len(waves) == row["budget"]
        and all(type(w) is list and len(w) == n for w in waves),
        "trace size",
    )
    count = terminal = 0
    for i in range(n):
        visits = columns(row, i)["visits"]
        exp, done = transition.check(
            boards[row["start"] + i], [w[i] for w in waves], visits
        )
        count += exp
        terminal += done
    require(
        all(natural(row[k]) for k in LOG[1:])
        and row["terminal"] == terminal
        and row["logical"] == n + count
        and row["padding"] == row["physical"] - row["logical"],
        "trace counters",
    )
    if row["mode"] == "host":
        require(
            row["host_tail_waves"] == sum(all(v is None for v in w) for w in waves),
            "wrong host tail",
        )


def verify(row, req, boards, labels, expected):
    known = {
        "type": "R",
        "id": req.name,
        "mode": req.mode,
        "start": req.start,
        "n": req.n,
        "budget": req.budget,
        "audit": req.audit,
        "waves": req.budget + 1,
        "physical": req.n * (req.budget + 1),
    }
    clocks = ("ns", "root_ns", "prepare_ns", "host_tail_ns", "host_tail_waves")
    sizes = ("tree_bytes", "workspace_bytes")
    require(
        set(row) == set(known) | set(WIDTHS) | set(LOG) | set(clocks) | set(sizes)
        and s.compact({k: row[k] for k in known}) == s.compact(known),
        "unexpected service reply",
    )
    require(
        all(natural(row[k]) for k in clocks)
        and row["root_ns"] > 0
        and row["ns"] > row["root_ns"] + row["prepare_ns"] + row["host_tail_ns"]
        and (row["host_tail_waves"] > 0) == (row["host_tail_ns"] > 0)
        and row["host_tail_waves"] <= req.budget,
        "invalid phase times",
    )
    if req.mode == "host":
        require(all(row[k] is None for k in sizes), "host tree estimate")
    else:
        require(
            not row["host_tail_waves"]
            and all(natural(row[k]) for k in sizes)
            and 0 < row["tree_bytes"] <= row["workspace_bytes"],
            "invalid tree allocation",
        )
    check_columns(row, labels)
    if req.audit:
        require(req.cell not in expected, "duplicate audit")
        replay(row, boards)
        expected[req.cell] = row
    else:
        require(all(row[k] is None for k in LOG), "trace during timing")
        previous = expected[req.cell]
        for k in (*WIDTHS, *sizes, "host_tail_waves"):
            require(
                s.compact(previous[k]) == s.compact(row[k]),
                f"unstable {k} for {req.name}",
            )
    return {k: v for k, v in row.items() if k not in WIDTHS and k not in LOG}


def storage(expected):
    seen = {}
    for req in expected.values():
        if req["mode"] != "host":
            k = req["n"], req["budget"], req["start"]
            v = req["tree_bytes"], req["workspace_bytes"]
            require(seen.setdefault(k, v) == v, "inconsistent resident storage")


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate reply key")
    return data


def read(folder, requests, boards, labels, expected):
    meta = s.read(folder / "run.json")
    require(
        meta["exit"] == 0
        and meta["sensor"] in (0, -15)
        and meta["commands"] == order.digest(order.commands(requests)),
        "worker status or schedule digest",
    )
    records = []
    with gzip.open(folder / "replies.jsonl.gz") as stream:
        setup = ready(json.loads(next(stream, b""), object_pairs_hook=unique))
        for wanted, raw in zip_longest(requests, stream):
            require(
                wanted is not None and raw is not None, "missing or extra service reply"
            )
            row = json.loads(raw, object_pairs_hook=unique)
            info = verify(row, wanted, boards, labels, expected)
            info["phase"] = wanted.phase
            records.append(info)
    require(
        setup["setup_ns"] + sum(r["ns"] for r in records) <= meta["elapsed_ns"],
        "worker time exceeds process",
    )
    return setup, records, meta
