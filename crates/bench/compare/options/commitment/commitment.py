"""Recompute all frozen policy outcomes without the Rust evaluator."""

import argparse
import csv
import hashlib
import math
import statistics
from collections import defaultdict
from functools import cache
from pathlib import Path

GAMMA = 0.97
LIMIT = 64
LAYOUTS = {"open": None, "near": 2, "middle": 5, "far": 9, "cliff": None}
TASKS = [f"{kind}-{layout}" for kind in ("dry", "slippery") for layout in LAYOUTS]
CONTRASTS = ["px", "xf", "fa", "pa"]
FIELDS = ["j", "raw", "steps", "decisions", "slots"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(cliff, s):
    if not cliff:
        return s
    return s - 24 if 24 <= s < 36 else s + 12


@cache
def law(task, s, a):
    kind, layout = task.split("-")
    cliff = layout == "cliff"
    q = 1.0 if kind == "dry" else (1.0 / 3 if cliff else 0.9)
    y, x = divmod(s, 12)
    out = []
    for offset, p in [(-1, (1 - q) * 0.5), (0, q), (1, (1 - q) * 0.5)]:
        if p <= 0:
            continue
        # The Cliff adapter reverses native labels back to Lake coordinates.
        dy, dx = [(0, -1), (1, 0), (0, 1), (-1, 0)][(a + offset) % 4]
        t = (
            (y + dy) * 12 + x + dx
            if 0 <= x + dx < 12 and 0 <= y + dy < (4 if cliff else 2)
            else s
        )
        if cliff:
            fall = 37 <= t < 47
            reward = -100.0 if fall else -1.0
            if fall:
                t = 36
            done = t == 47
        else:
            reward = float(t == 11)
            done = t in (11, LAYOUTS[layout])
        out.append((p, t, reward, done))
    return tuple(out)


@cache
def evaluate(task, labels, commit):
    cliff = task.endswith("cliff")
    mass = {(36 if cliff else 0, False): 1.0}
    j = raw = steps = decisions = slots = 0.0
    for t in range(LIMIT):
        next_mass = defaultdict(float)
        for (s, live), weight in mass.items():
            z = key(cliff, s)
            current = live and z < 11
            action = int(labels[z])
            entry = not current and action == 4
            require(not entry or z < 10, "illegal skill entry")
            keep = commit and (current or entry)
            command = 2 if current or entry else action
            steps += weight
            if not current:
                decisions += weight
            if entry:
                slots += weight
            for p, n, r, done in law(task, s, command):
                share = weight * p
                j += GAMMA**t * share * r
                raw += share * r
                if not done:
                    next_mass[n, keep] += share
        mass = next_mass
    return j, raw, steps, decisions, slots


def score(r, k):
    return float(r[k])


def check(r):
    task = r["task"]
    _name, layout = task.split("-")
    require(int(r["first"]) == 100_000 * int(r["block"]), "bad seed")
    require(int(r["episodes"]) == 4096 and int(r["visits"]) == 16, "wrong schedule")
    require(4096 <= int(r["steps"]) <= 4096 * LIMIT, "collection size")
    cliff = layout == "cliff"
    live = {
        key(cliff, s)
        for s in range(37 if cliff else 24)
        if cliff or s not in (11, LAYOUTS[layout])
    }
    require(int(r["roots"]) == len(live), "missing roots")
    require(int(r["starts"]) == len(live.intersection(range(10))), "invalid starts")
    require(
        int(r["outcomes"]) >= 4 * len(live) and 0 <= score(r, "error") <= 1e-8,
        "model construction",
    )
    require(
        int(r["endpoints"]) >= int(r["starts"]) > 0
        and int(r["updates"]) >= LIMIT * int(r["starts"]),
        "option support",
    )
    for arm in "pxa":
        moves = r[arm + "_moves"]
        require(len(moves) == (60 if cliff else 24), "bad width")
        require({i for i, a in enumerate(moves) if a != "x"} == live, "layout mismatch")
        require(
            all(
                a in "0123x" or a == "4" and i < 10 and arm != "p"
                for i, a in enumerate(moves)
            ),
            "bad move",
        )
        require(0 < int(r[arm + "_rows"]) <= 16 * len(live), "recurrent calls")
    worst = 0.0
    for arm in "pxfa":
        moves = r[("a" if arm == "f" else arm) + "_moves"]
        ref = evaluate(task, moves, arm == "a")
        for stat, x in zip(FIELDS, ref, strict=True):
            y = score(r, arm + "_" + stat)
            require(
                abs(x - y) <= 1e-10 * (1 + abs(x)), f"{arm} {stat} mismatch {x} vs {y}"
            )
            worst = max(worst, abs(x - y))
        require(1 <= int(r[arm + "_check"]) <= 64, "trace length")
    contrasts = [score(r, b + "_j") - score(r, a + "_j") for a, b in CONTRASTS]
    require(
        abs(math.fsum(contrasts[:-1]) - contrasts[-1]) <= 1e-10, "broken decomposition"
    )
    return worst


def read(path, blocks):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = {(r["task"], int(r["block"])) for r in rows}
    expected = {(task, i) for task in TASKS for i in blocks}
    require(len(rows) == len(keys) and keys == expected, "incomplete panel")
    errors = []
    for r in rows:
        try:
            errors.append(check(r))
        except Exception as exc:
            raise ValueError(f"{r['task']} {r['block']}: {exc}") from exc
    print(path.name, len(rows), "max_error", max(errors))
    return rows


def estimate(xs):
    return statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))


def summary(fits):
    for panel in (201, 209):
        for task in TASKS:
            rows = [
                r
                for r in fits
                if panel <= int(r["block"]) < panel + 8 and r["task"] == task
            ]
            out = {"panel": panel, "task": task, "n": len(rows)}
            require(len(rows) == 8, "wrong number of blocks")
            for arm in "pxfa":
                for key_ in FIELDS:
                    name = arm + "_" + key_
                    out[name] = statistics.fmean(score(r, name) for r in rows)
            for arm in "pxa":
                out[arm + "_rows"] = sum(int(r[arm + "_rows"]) for r in rows)
            for pair in CONTRASTS:
                a, b = pair
                raw = [score(r, a + "_j") for r in rows]
                deltas = [
                    score(r, b + "_j") - x for r, x in zip(rows, raw, strict=True)
                ]
                out[pair], out[pair + "_se"] = estimate(deltas)
                for sign, label in [(1, "wins"), (-1, "losses")]:
                    out[pair + "_" + label] = sum(
                        sign * y > 1e-10 * (1 + abs(x))
                        for x, y in zip(raw, deltas, strict=True)
                    )
                out[pair + "_min"] = min(deltas)
                out[pair + "_worst"] = rows[deltas.index(min(deltas))]["block"]
            yield out


def csv_text(rows):
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    fits = read(args.folder / "first.csv", range(201, 209)) + read(
        args.folder / "second.csv", range(209, 217)
    )
    rows = list(summary(fits))
    data = csv_text(rows).encode()
    target = args.folder / "summary.csv"
    if args.write:
        target.write_bytes(data)
    require(target.read_bytes() == data, "summary mismatch")
    print("summary", len(rows), "sha256", hashlib.sha256(data).hexdigest())
