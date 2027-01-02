"""Check frozen-tree crossovers, replay the old controls, and retain each paired fit."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effects import PANELS, TASKS, filename, mean_se, require, valid_policy

ALL = PANELS | {31843000: "fresh_a", 31844000: "fresh_b"}
N = 256
TOL = 1e-9
ARMS = ("PA", "PM", "AA", "AM", "MA", "MM", "DA", "DM")
WEIGHTS = tuple(f"s{1 << i}" for i in range(8))
COUNTS = (
    "draws",
    "roots",
    "paths",
    "transitions",
    "pilot_rows",
    "a_rows",
    "m_rows",
    "visited_a",
    "visited_m",
)
FIXED = ("trust", "draws", "roots", "paths", "visited_a", "visited_m")
FIELDS = (
    "trust",
    *COUNTS,
    "error_a",
    "error_m",
    *WEIGHTS,
    *ARMS,
    *("p" + arm for arm in ARMS),
)
REVERSALS = (
    ("fixed_a", "fixed_m"),
    ("alloc_a", "alloc_m"),
    ("greedy", "played"),
    ("direct", "allocation"),
    ("direct", "played"),
    ("allocation", "played"),
    ("direct", "full"),
    ("greedy", "full"),
    ("played", "full"),
)


def records(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)), "invalid CSV header")
        return list(reader)


def load(path, first):
    fits = {}
    header = False
    with path.open() as f:
        for line in f:
            if not line.startswith("cross,"):
                continue
            _, task, raw, *fields = line.strip().split(",")
            if task == "task":
                require(
                    not header and raw == "seed" and tuple(fields) == FIELDS,
                    "wrong log schema",
                )
                header = True
                continue
            seed = int(raw)
            require(
                header and task in TASKS and first <= seed < first + N, "unexpected fit"
            )
            require((task, seed) not in fits, "duplicate fit")
            fits[task, seed] = dict(zip(FIELDS, fields, strict=True))
    require(len(fits) == N * len(TASKS), "incomplete panel")
    return fits


def decode(task, seed, source, *, compact):
    """An earlier arm's name can stand for its exact policy in the same CSV row."""
    r = {"seed": seed}
    for key in FIELDS:
        value = source[key]
        if key.startswith("p") and key[1:] in ARMS:
            if compact and value in ARMS:
                require("p" + value in r, "forward policy reference")
                value = r["p" + value]
            require(valid_policy(task, value), "illegal policy")
        else:
            value = int(value) if key in COUNTS else float(value)
            require(math.isfinite(value), "nonfinite input")
        r[key] = value
    draws, roots, paths, visited = {
        "Lake": (704, 11, 176, 44),
        "Cliff": (2368, 37, 592, 148),
        "Contracts": (128, 1, 64, 8),
    }[task]
    require(
        (r["draws"], r["roots"], r["paths"]) == (draws, roots, paths), "wrong workload"
    )
    require(paths <= r["transitions"] <= paths * 128, "wrong path work")
    require(r["pilot_rows"] == r["a_rows"], "pilot changed work")
    for arm in ("a", "m"):
        require(r["visited_" + arm] == visited, "incomplete action coverage")
        require(visited <= r[arm + "_rows"] <= 128 * roots, "wrong search work")
        require(0 <= r["error_" + arm] <= TOL, "bad matched replay")
    require(min(r[w] for w in WEIGHTS) >= 0, "negative mixture")
    require(abs(math.fsum(r[w] for w in WEIGHTS) - 1) < 1e-12, "wrong mixture mass")
    values = {}
    for a in ARMS:
        require(values.setdefault(r["p" + a], r[a]) == r[a], "policy score mismatch")
    return r


def encode(row):
    out = {k: str(v or 0) for k, v in row.items() if k not in FIXED}
    seen = {}
    for arm in ARMS:
        policy = row["p" + arm]
        out["p" + arm] = seen.get(policy, policy)
        seen.setdefault(policy, arm)
    return out


def check_controls(root, task, first, rows):
    # The old fit summaries were printed to twelve significant digits.
    prior = next(
        x
        for x in records(root / "fits.csv")
        if x["task"] == task and int(x["first"]) == min(PANELS)
    )

    def same(x, y):
        return float(f"{x:.12g}") == float(y)

    require(all(same(r["trust"], prior["trust"]) for r in rows), "changed trust")
    if first not in PANELS:
        return
    actions = records(root / "changes" / filename(task, first))
    scores = records(root / f"scores-{task.lower()}-{first}.csv")
    for row, policy, score in zip(rows, actions, scores, strict=True):
        require(
            row["seed"] == int(policy["seed"]) == int(score["seed"]),
            "wrong control seed",
        )
        for p, a, key in (("PA", "A_128", "base"), ("PM", "MS_128", "other")):
            require(
                row["p" + p] == policy[key] and row[p] == float(score[a]),
                "changed policy or score",
            )
    ref = next(
        x
        for x in records(root / "fits.csv")
        if x["task"] == task and int(x["first"]) == first
    )
    for key in (*WEIGHTS, "transitions"):
        expected = ref["train_s" if key == "transitions" else key]
        require(
            same(math.fsum(r[key] for r in rows) / N, expected), "changed calibration"
        )
    expected = {
        x["arm"]: x["rows128"]
        for x in records(root / "arms.csv")
        if x["task"] == task and int(x["first"]) == first
    }
    for key, arm in (("a_rows", "A"), ("m_rows", "MS")):
        require(
            same(math.fsum(r[key] for r in rows) / N, expected[arm]),
            "changed search work",
        )


def effects(x):
    fixed_a, fixed_m = x["AM"] - x["AA"], x["MM"] - x["MA"]
    alloc_a, alloc_m = x["MA"] - x["AA"], x["MM"] - x["AM"]
    direct, allocation = (fixed_a + fixed_m) / 2, (alloc_a + alloc_m) / 2
    play_a, play_m = x["PA"] - x["AA"], x["PM"] - x["MM"]
    played, play = x["PM"] - x["PA"], play_m - play_a
    require(abs(direct + allocation + play - played) <= TOL, "incomplete attribution")
    return {
        "direct": direct,
        "allocation": allocation,
        "play": play,
        "played": played,
        "full": x["DM"] - x["DA"],
        "greedy": x["MM"] - x["AA"],
        "abs_direct": abs(direct),
        "abs_alloc": abs(allocation),
        "abs_gap": abs(direct) - abs(allocation),
        "fixed_a": fixed_a,
        "fixed_m": fixed_m,
        "alloc_a": alloc_a,
        "alloc_m": alloc_m,
        "interaction": fixed_m - fixed_a,
        "play_a": play_a,
        "play_m": play_m,
    }


def summarize(task, first, rows, output):
    panel = {"task": task, "first": first}
    meta = panel.copy()
    for field in FIXED:
        (value,) = {r[field] for r in rows}
        meta[field] = value
    for field in ("transitions", "pilot_rows", "a_rows", "m_rows", *ARMS):
        meta[field] = math.fsum(x[field] for x in rows) / N
    for arm in ("A", "M"):
        changes = [
            sum(a != b for a, b in zip(x["pP" + arm], x["p" + arm * 2], strict=True))
            for x in rows
        ]
        meta["moves_" + arm] = sum(changes)
        meta["flips_" + arm] = sum(n > 0 for n in changes)
        meta["max_error_" + arm] = max(x["error_" + arm.lower()] for x in rows)
    output["panels"].append(meta)
    diffs = [effects(r) for r in rows]
    for name in diffs[0]:
        values = [x[name] for x in diffs]
        mean, se = mean_se(values)
        output["effects"].append(
            panel
            | {
                "effect": name,
                "mean": mean,
                "se": se,
                "gains": sum(v > TOL for v in values),
                "losses": sum(v < -TOL for v in values),
                "min": min(values),
                "min_seed": first + values.index(min(values)),
                "max": max(values),
                "max_seed": first + values.index(max(values)),
            }
        )
    for a, b in REVERSALS:
        seeds = [
            str(i)
            for i, x in enumerate(diffs, first)
            if (x[a] < -TOL and x[b] > TOL) or (x[a] > TOL and x[b] < -TOL)
        ]
        output["opposite"].append(
            panel
            | {
                "from": a,
                "to": b,
                "count": len(seeds),
                "seeds": " ".join(seeds),
            }
        )


def audit(root, folder, logs, save, fit=None):
    output = {"panels": [], "effects": [], "opposite": []}
    selected = None
    controls = (
        {}
        if save
        else {(r["task"], int(r["first"])): r for r in records(folder / "panels.csv")}
    )
    for first, name in ALL.items():
        source = load(logs / f"{name}.log", first) if logs else None
        for task in TASKS:
            table = f"rows-{task.lower()}-{first}"
            if source:
                rows = [
                    decode(task, i, source[task, i], compact=False)
                    for i in range(first, first + N)
                ]
            else:
                rows = []
                meta = controls[task, first]
                for i, record in zip(
                    range(first, first + N),
                    records(folder / f"{table}.csv"),
                    strict=True,
                ):
                    require(i == int(record["seed"]), "wrong seed")
                    rows.append(decode(task, i, meta | record, compact=True))
            check_controls(root, task, first, rows)
            if fit and task == fit[0] and first <= fit[1] < first + N:
                r = rows[fit[1] - first]
                selected = {"task": task, **r, "effects": effects(r)}
            summarize(task, first, rows, output)
            output[table] = [encode(row) for row in rows]
    require(not fit or selected is not None, "unknown task or seed")
    if save:
        folder.mkdir()
    for table, rows in output.items():
        path = folder / f"{table}.csv"
        if save:
            with path.open("x", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            require(
                records(path) == [{k: str(v) for k, v in row.items()} for row in rows],
                f"mismatch in {table}",
            )
    if selected is not None:
        print(json.dumps(selected, indent=2, allow_nan=False))
    else:
        print("Verified 3072 fits and both played policies on the 1536 original fits.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "root", type=Path, help="parent of the original scores and changes"
    )
    cli.add_argument("folder", type=Path, help="crossover archive")
    cli.add_argument(
        "--fit",
        nargs=2,
        metavar=("TASK", "SEED"),
        help="decode one complete fit after checking",
    )
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--save", type=Path, help="create an archive from four Rust logs"
    )
    source.add_argument(
        "--replay", type=Path, help="compare all archived fields with Rust logs"
    )
    args = cli.parse_args()
    fit = (args.fit[0], int(args.fit[1])) if args.fit else None
    audit(args.root, args.folder, args.save or args.replay, bool(args.save), fit)


if __name__ == "__main__":
    main()
