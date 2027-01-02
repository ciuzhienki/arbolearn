"""Replay admission at every cap using fixed one-row actions and uniform bounds."""

import argparse
import csv
import heapq
import itertools
import json
import random
from pathlib import Path

import batch
import traces
import width_cost

N = 32


def braking(ep):
    x, scaled = ep["initial"]
    v = scaled * 0.4
    for action in ep["actions"]:
        terminal = []
        for u in (-1, 0, 1):
            next_v = 0.75 * v + 0.12 * u
            next_x = x + next_v
            stop = max(abs(next_v) - 0.12, abs(next_x) - 0.13)
            escape = abs(next_x) - 1.6
            # The error allowance in the braking protocol covers reset and observation rounding.
            assert min(abs(stop), abs(escape)) > float(traces.SLACK)
            terminal.append(stop <= 0 or escape > 0)
        yield sum(terminal)
        v = 0.75 * v + 0.12 * (action - 1)
        x += v


def trajectory(task, ep, final_only):
    n = ep["steps"]
    edges = [4, 3, 2, 1] if task == "dispatch" else [traces.TASKS[task][1]] * n
    if final_only:
        missed = [0] * (n - 1) + [ep["edges"] - ep["leaves"]]
    else:
        assert task == "braking"
        missed = list(braking(ep))
    leaves = [x - y for x, y in zip(edges, missed, strict=True)]
    assert (
        min(leaves) >= 0 and sum(edges) == ep["edges"] and sum(leaves) == ep["leaves"]
    )
    return (
        list(itertools.accumulate(edges, initial=0)),
        list(itertools.accumulate(leaves, initial=0)),
        sum(1 << i for i, n in enumerate(leaves) if n),
    )


def trajectories(r, wide):
    single = r["widths"][1]["search"]
    assert single == r["widths"][0]["search"]
    steps = wide["search"]["turns"]
    # Check whether every missing child belongs to a lane on its last step.
    final_only = all(
        sum(x["edges"] - x["leaves"] for x in single if x["steps"] <= i)
        == work - leaves
        for i, (_, work, leaves) in enumerate(steps, 1)
    )
    paths = [trajectory(r["task"], x, final_only) for x in single]
    for time, (_, model, nn) in enumerate(steps, 1):
        assert sum(a[min(time, len(a) - 1)] for a, _, _ in paths) == model
        assert sum(b[min(time, len(b) - 1)] for _, b, _ in paths) == nn
    return paths


def tasks():
    path = traces.ARCHIVE / "screen"
    with (path / "batch.jsonl").open() as fp:
        for (r, _), x in zip(
            traces.records(path / "evidence.jsonl"), map(json.loads, fp), strict=True
        ):
            wide = batch.restore(x, r)
            paths = trajectories(r, wide)
            yield r, wide, paths


def make(r, paths, mode):
    run = r["widths"][mode]
    p, q = run["direct"], run["search"]
    lo, hi = traces.limits(r["task"], p[0]["initial"])[0]
    values = [x["reward"] for x in q] + [lo, hi]
    # All denominators are powers of two. Only the final division rounds.
    pairs = [x.as_integer_ratio() for x in values]
    unit = max(b for a, b in pairs)
    *rewards, l, h = [a * (unit // b) for a, b in pairs]
    target = run["means"][0]
    d = [x["steps"] for x in p]
    n = [x["steps"] for x in q]
    return {
        "l": l,
        "h": h,
        "unit": unit * N,
        "rewards": rewards,
        "target": target,
        "d": d,
        "n": n,
        "paths": paths,
        "pick": run["pick"],
    }


def decide(low, high, target, unit):
    if high / unit <= target:
        return 0
    if low / unit > target:
        return 1
    return None


def needed(low, high, delta, target, unit, cap):
    """Clip the minimum decisive completion count to current capacity.

    Check both extremes separately using all low rewards or all high rewards.
    """
    a, b = 1, cap
    while a < b:
        m = (a + b) // 2
        if (low + m * delta) / unit <= target < (high - m * delta) / unit:
            a = m + 1
        else:
            b = m
    return a


def simulate(order, width, rule, *, l, h, unit, rewards, target, d, n, paths, pick):
    # Only finish times matter when the controller is invariant to its batch.
    slots = [0] * width
    for i in order:
        heapq.heapreplace(slots, slots[0] + d[i])
    dcalls = max(slots)
    direct = sum(d)
    low, high = N * l, N * h
    launched = []
    active = []
    clock = 0
    completed = 0
    while True:
        winner = decide(low, high, target, unit)
        if winner is not None:
            assert winner == pick
            break
        cap = min(width, N - completed)
        if rule == "admit":
            cap = needed(low, high, h - l, target, unit, cap)
        assert cap >= len(active)
        while len(active) < cap:
            i = order[len(launched)]
            heapq.heappush(active, (clock + n[i], i))
            launched.append((clock, i))
        clock = active[0][0]
        while active and active[0][0] == clock:
            _, i = heapq.heappop(active)
            completed += 1
            low += rewards[i] - l
            high += rewards[i] - h
    used = work = leaves = mask = partial = 0
    for t, i in launched:
        count = min(clock - t, n[i])
        if count < n[i]:
            partial += count
        used += count
        edges, live, bits = paths[i]
        work += edges[count]
        leaves += live[count]
        mask |= bits << t
    scalls = (mask & ((1 << clock) - 1)).bit_count()
    if rule == "admit":
        assert not active and not partial
    return {
        "width": width,
        "rule": rule,
        "pick": pick,
        "finished": completed,
        "partial": partial,
        "active": len(active),
        "unstarted": N - len(launched),
        "direct": direct,
        "search": used,
        "env": direct + used,
        "model": work,
        "leaves": leaves,
        "rows": leaves + direct,
        "dcalls": dcalls,
        "scalls": scalls,
        "calls": dcalls + scalls,
        "ticks": clock,
        "empty": clock - scalls,
        "dlo": low / unit,
        "dhi": high / unit,
    }


def check(r, wide, paths):
    order = list(range(N))
    for mode in (0, 1):
        setup = make(r, paths, mode)
        row = simulate(order, N, "fixed", **setup)
        run = r["widths"][mode]
        t, slot, bounds = batch.certificate(
            run["direct"], run["search"], *wide["task_limits"]
        )
        assert (t, slot, bounds[1]) == (
            row["ticks"],
            row["pick"],
            [row["dlo"], row["dhi"]],
        )
        if mode == 0:
            ordinary = row
            assert row["ticks"] == len(wide["prefix"]["turns"])
            assert row["finished"] == len(wide["events"])
            assert [row["model"], row["leaves"]] == wide["prefix"]["turns"][-1][1:]
    return ordinary


def enumerate_runs(r, paths):
    setup = make(r, paths, 1)
    order = list(range(N))
    for offset in range(33):
        if offset:
            order = random.Random(r["seed"] * 4096 + offset).sample(range(N), N)
        single = simulate(order, 1, "fixed", **setup)
        for width, rule in itertools.product(range(1, N + 1), ("fixed", "admit")):
            row = simulate(order, width, rule, **setup)
            if rule == "admit":
                assert all(
                    row[k] == single[k]
                    for k in (
                        "pick",
                        "finished",
                        "env",
                        "model",
                        "leaves",
                        "dlo",
                        "dhi",
                    )
                )
            yield dict(
                panel=r["panel"], task=r["task"], seed=r["seed"], shuffle=offset, **row
            )


def run(out, source):
    out.mkdir(exist_ok=True, parents=True)
    examples = []
    totals = {}
    timings = []
    checks = []
    packed = []
    fields = ("task", "shuffle", "width", "rule")
    raw = source or traces.ARCHIVE / "screen/width/measured.jsonl"
    with raw.open() as fp:
        for r, wide, paths in tasks():
            prefix = check(r, wide, paths)
            if source:
                records = [json.loads(next(fp)) for _ in range(2 * N)]
                item = width_cost.pack(records)
                assert width_cost.restore(item, r, paths) == records
                packed.append(batch.encode(item) + "\n")
            else:
                records = width_cost.restore(json.loads(next(fp)), r, paths)
            measured = list(width_cost.inspect(records, r))
            timings.extend(measured)
            if r["panel"] != "pilot":
                checks.append(
                    width_cost.crosscheck(measured, prefix, wide["elapsed_ns"])
                )
            for row in enumerate_runs(r, paths):
                if row["shuffle"] == 0:
                    examples.append(row)
                if row["panel"] == "pilot":
                    continue
                key = tuple(row[k] for k in fields)
                block = totals.setdefault(key, dict(zip(fields, key, strict=True)))
                for name in (
                    "finished",
                    "active",
                    "unstarted",
                    "partial",
                    "direct",
                    "search",
                    "env",
                    "model",
                    "leaves",
                    "rows",
                    "dcalls",
                    "scalls",
                    "calls",
                    "ticks",
                    "empty",
                ):
                    block[name] = block.get(name, 0) + row[name]
        assert next(fp, None) is None
    if source:
        (out / "measured.jsonl").write_text("".join(packed))
    for name, values in (
        ("cases", examples),
        ("totals", list(totals.values())),
        ("timings", timings),
    ):
        with (out / f"{name}.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    width_cost.summary(timings, examples, totals)
    width_cost.errors(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, help="Complete Rust records")
    args = parser.parse_args()
    run(args.out, args.source)
