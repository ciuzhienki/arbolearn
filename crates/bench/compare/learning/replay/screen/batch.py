"""Check the first full-batch decision against archived episodes."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from fractions import Fraction as F
from pathlib import Path

import traces


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(record):
    return hashlib.sha256(encode(record).encode()).hexdigest()


def save(record):
    """Store the terminal child counts that the full validation lacks."""
    prior = 0
    terms = []
    for t, (_, work, nn) in enumerate(record["search"]["turns"], 1):
        missing = work - nn
        if prior != missing:
            terms.append([t, missing - prior])
        prior = missing
    return {
        **{
            k: record[k]
            for k in ("panel", "task", "seed", "pick", "bounds", "elapsed_ns")
        },
        "ticks": len(record["prefix"]["turns"]),
        "terms": terms,
        "sha256": digest(record),
    }


def restore(compact, original):
    wide = original["widths"][0]
    task = original["task"]
    meta = {k: original[k] for k in traces.META}
    for k in ("panel", "task", "seed"):
        assert compact[k] == meta[k]
    modes = {}
    for arm in ("direct", "search"):
        base = wide[arm]
        epochs = []
        counts = dict(compact["terms"])
        work = missed = 0
        for t in range(1, max(x["steps"] for x in base) + 1):
            size = sum(x["steps"] >= t for x in base)
            if arm == "search":
                work += size * (5 - t if task == "dispatch" else traces.TASKS[task][1])
                missed += counts.get(t, 0)
            epochs.append([size, work, work - missed])
        modes[arm] = {
            "episodes": [[x[k] for k in ("reward", "steps", "end")] for x in base],
            "actions": ["".join(map(str, x["actions"])) for x in base],
            "turns": epochs,
        }
    t = compact["ticks"]
    search = modes["search"]
    events = sorted(
        [
            [j, n, reward]
            for j, (reward, n, _) in enumerate(search["episodes"])
            if n <= t
        ],
        key=lambda e: e[1],
    )
    record = {
        **meta,
        **modes,
        "prefix": {
            "episodes": [],
            "actions": [a[:t] for a in search["actions"]],
            "turns": search["turns"][:t],
        },
        "task_limits": list(traces.limits(task, wide["direct"][0]["initial"])[0]),
        "means": wide["means"],
        "events": events,
        **{k: compact[k] for k in ("pick", "bounds", "elapsed_ns")},
    }
    assert digest(record) == compact["sha256"] and save(record) == compact
    return record


def certificate(a, b, lo, hi):
    def estimate(visit, rest):
        return float(
            (sum(F(x["reward"]) for x in visit) + (32 - len(visit)) * F(rest)) / 32
        )

    baseline = estimate(a, lo)
    for time in range(max(x["steps"] for x in b) + 1):
        done = [x for x in b if x["steps"] <= time]
        floor, ceiling = estimate(done, lo), estimate(done, hi)
        if baseline >= ceiling or baseline < floor:
            return time, int(floor > baseline), [[baseline, baseline], [floor, ceiling]]
    raise ValueError("no completion")


def inspect(record, original):
    task = record["task"]
    assert {k: record[k] for k in traces.META} == {k: original[k] for k in traces.META}
    wide = original["widths"][0]
    lo, hi = traces.limits(task, wide["direct"][0]["initial"])[0]
    assert [lo, hi] == record["task_limits"]
    for arm in ("direct", "search"):
        old = wide[arm]
        new = record[arm]
        assert len(new["actions"]) == len(new["episodes"]) == len(old) == 32
        for x, actions, ep in zip(old, new["actions"], new["episodes"], strict=True):
            assert list(map(int, actions)) == x["actions"]
            assert ep == [x["reward"], x["steps"], x["end"]]
        assert len(new["turns"]) == max(x["steps"] for x in old)
        work = 0
        live = 0
        for t, (batch, model, leaves) in enumerate(new["turns"], 1):
            assert batch == sum(x["steps"] >= t for x in old)
            if arm == "search":
                work += batch * (5 - t if task == "dispatch" else traces.TASKS[task][1])
            assert model == work and live <= leaves <= work
            live = leaves
        assert work == sum(x["edges"] for x in old)
        assert live == sum(x["leaves"] for x in old)
    a, b = wide["direct"], wide["search"]
    prefix = record["prefix"]
    full = record["search"]
    t, pick, expected = certificate(a, b, lo, hi)
    assert expected == record["bounds"]
    assert pick == record["pick"] == wide["pick"] and record["means"] == wide["means"]
    assert prefix["turns"] == full["turns"][:t]
    assert prefix["actions"] == [path[:t] for path in full["actions"]]
    events = sorted(
        [[j, v["steps"], v["reward"]] for j, v in enumerate(b) if v["steps"] <= t],
        key=lambda item: item[1],
    )
    assert events == record["events"]
    completed = sum(e[1] for e in events)
    partial = t * (32 - len(events))
    used = sum(batch for batch, _, _ in prefix["turns"])
    assert used == completed + partial
    env_a = sum(x["steps"] for x in a)
    env_b = sum(x["steps"] for x in b)
    _, work, live = prefix["turns"][-1] if t else (0, 0, 0)
    _, all_work, all_live = full["turns"][-1]
    direct_ns, full_ns, stopped_ns = record["elapsed_ns"]
    return {
        **{k: record[k] for k in traces.META},
        "pick": pick,
        "ticks": t,
        "full_ticks": len(full["turns"]),
        "finished": len(events),
        "direct": env_a,
        "search": env_b,
        "completed": completed,
        "unfinished": partial,
        "used": env_a + used,
        "full": env_a + env_b,
        "saved": env_b - used,
        "used_model": work,
        "model": all_work,
        "saved_model": all_work - work,
        "used_leaves": live,
        "leaves": all_live,
        "saved_leaves": all_live - live,
        "direct_ns": direct_ns,
        "full_ns": full_ns,
        "stopped_ns": stopped_ns,
    }


def summary(rows):
    total = {
        k: sum(x[k] for x in rows)
        for k in (
            "finished",
            "direct",
            "search",
            "completed",
            "unfinished",
            "used",
            "full",
            "saved",
            "used_model",
            "model",
            "saved_model",
            "used_leaves",
            "leaves",
            "saved_leaves",
            "direct_ns",
            "full_ns",
            "stopped_ns",
        )
    }
    print(len(rows), "fits", sum(r["saved"] > 0 for r in rows), "early", total)
    for k in ("direct_ns", "full_ns", "stopped_ns"):
        values = sorted(x[k] / 1000000 for x in rows)
        print(
            k,
            "median ms",
            round(statistics.median(values), 3),
            "P95",
            round(values[math.ceil(0.95 * len(values)) - 1], 3),
        )
    print(
        "paired faster",
        sum(r["stopped_ns"] < r["full_ns"] for r in rows),
        "summed full/prefix",
        round(total["full_ns"] / total["stopped_ns"], 4),
        "saved real %",
        round(100 * total["saved"] / total["full"], 4),
        "saved model %",
        round(100 * total["saved_model"] / total["model"], 4),
    )
    return total


def analyze(out, source=None):
    out.mkdir(exist_ok=True, parents=True)
    archive = traces.ARCHIVE / "screen"
    raw = source or archive / "batch.jsonl"
    rows = []
    packed = []
    with raw.open() as fp:
        for x, (r, _) in zip(
            map(json.loads, fp), traces.records(archive / "evidence.jsonl"), strict=True
        ):
            if source:
                item = save(x)
                assert restore(item, r) == x
                packed.append(encode(item) + "\n")
            else:
                x = restore(x, r)
            rows.append(inspect(x, r))
    if source:
        (out / "batch.jsonl").write_text("".join(packed))
    with (out / "batch.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for task in traces.TASKS:
        print(task)
        pooled = [r for r in rows if r["panel"] != "pilot" and r["task"] == task]
        totals = summary(pooled)
        print(
            "early fits",
            [
                (r["seed"], r["finished"], r["ticks"], r["saved"], r["unfinished"])
                for r in pooled
                if r["saved"] > 0
            ],
        )
        if task == "cartpole":
            assert [totals[k] for k in ("saved", "full", "saved_model", "model")] == [
                2964,
                63843,
                5928,
                51888,
            ]
        elif task == "braking":
            assert [totals[k] for k in ("saved_model", "model")] == [30, 7830]
        else:
            assert totals["saved_model"] == totals["saved"] == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--source", type=Path, help="Optional complete Rust JSONL records"
    )
    args = parser.parse_args()
    analyze(args.out, args.source)
