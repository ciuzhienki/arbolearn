"""Verify the fixed response to an attenuated backup on the mixed tree."""
# usage: response.py ROOT FOLDER [--fit TASK SEED] [--save LOGS | --replay LOGS]

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

import review
from evidence import verify
from review import (
    TASKS,
    TOL,
    N,
    cross,
    records,
    require,
    screen,
    summarize,
    valid_policy,
)
from truth import reset_return

OLD = (*cross.ALL, *review.FRESH)
FRESH = {31849000: "fresh_a", 31850000: "fresh_b"}
ARMS = ("AP", "MP", "MA", "MQ", "MV", "MD")
PAIRS = (*((a, "AP") for a in ARMS[1:]), ("MD", "MP"))
WEIGHTS = cross.WEIGHTS
WORK = ("a_rows", "m_rows", "transitions")
FIXED = ("trust", "draws", "roots")
ERRORS = ("first_error", "mixed_error")
COUNTS = ("flat", "reduced", "changes")
FIELDS = (
    "seed",
    *FIXED,
    *WORK,
    *WEIGHTS,
    "edges",
    "coverage",
    *ERRORS,
    "weight",
    *COUNTS,
    *ARMS,
    *("p" + a for a in ARMS),
    "traces",
)
FLOAT = ("trust", *WEIGHTS, *ERRORS, "weight", *ARMS)


def load(path, starts):
    rows = {}
    n = 0
    with path.open() as source:
        for line in source:
            if not line.startswith("response,"):
                continue
            _, task, *parts = line.strip().split(",")
            if task == "task":
                require(
                    n < len(starts)
                    and tuple(parts) == FIELDS
                    and len(rows) == n * len(TASKS) * N,
                    "wrong panel header",
                )
                first = starts[n]
                n += 1
                continue
            data = dict(zip(FIELDS, parts, strict=True))
            seed = int(data["seed"])
            key = (task, seed)
            require(n and task in TASKS and first <= seed < first + N, "unexpected fit")
            require(key not in rows, "duplicate fit")
            rows[key] = data
    require(
        n == len(starts) and len(rows) == n * len(TASKS) * N, "missing panel or fit"
    )
    return rows


def controls(root, table, task, first, meta):
    """Recover every overlapping control, including ordinary replay on mixed visits."""
    if first not in OLD:
        yield from [{}] * N
        return
    previous = records(root / "readout" / table)
    original = records(root / "cross" / table) if first in cross.ALL else [None] * N
    for i, saved, old in zip(range(first, first + N), previous, original, strict=True):
        ref = review.prior(meta, task, i, old) if old else {}
        fit, _ = review.unpack(task, i, meta, ref, None, saved)
        result = {k: fit[k] for k in review.WORK}
        for arm in ("AP", "MP", "MQ", "MV"):
            result[arm] = fit[arm]
            result["p" + arm] = fit["p" + arm]
        if old:
            x = cross.decode(task, i, meta | old, compact=True)
            for k in ("MA", "pMA", "transitions", *WEIGHTS):
                result[k] = x[k]
        yield result


def decode(task, seed, meta, base, data, compact):
    """Use exact policy aliases only within a fit. Do not store duplicated controls."""
    fixed = {k: (float if k in FLOAT else int)(meta[k]) for k in FIXED}
    fixed["coverage"] = int(meta["visited_m"])
    known = fixed | base
    if compact:
        known["edges"] = base["m_rows"] if base else int(data["m_rows"])
    row = {}
    archive = {}
    for k in (
        "seed",
        *FIXED,
        *WORK,
        *WEIGHTS,
        "edges",
        "coverage",
        *ERRORS,
        "weight",
        *COUNTS,
    ):
        value = (
            known[k]
            if compact and k in known
            else (float if k in FLOAT else int)(data[k])
        )
        require(math.isfinite(value), "nonfinite value")
        require(k not in known or value == known[k], f"changed {k}")
        row[k] = value
        if k not in known and k != "edges":
            archive[k] = value
    require(row["seed"] == seed, "misaligned fit")
    require(row["edges"] == row["m_rows"], "wrong replay cost")
    for k in review.WORK:
        require(row["coverage"] <= row[k] <= 128 * row["roots"], "wrong inference work")
    paths = int(meta["paths"])
    require(paths <= row["transitions"] <= 128 * paths, "wrong training work")
    require(all(0 <= row[k] <= TOL for k in ERRORS), "replay discrepancy")
    require(
        min(row[k] for k in WEIGHTS) >= 0
        and abs(math.fsum(row[k] for k in WEIGHTS) - 1) < 1e-12,
        "invalid mixture",
    )
    seen = {}
    scores = {}
    for a in ARMS:
        p = "p" + a
        if not compact:
            score, policy = float(data[a]), data[p]
        elif a in base:
            score, policy = base[a], base[p]
        elif data[a] in ARMS:
            source = data[a]
            require(source in row, "forward policy reference")
            score, policy = row[source], row["p" + source]
        else:
            raw, policy = data[a].split(":")
            score = float(raw)
        require(valid_policy(task, policy) and math.isfinite(score), "invalid policy")
        require(scores.setdefault(policy, score) == score, "conflicting returns")
        require(
            abs(reset_return(task, seed, policy) - score) <= TOL, "wrong reset return"
        )
        if a in base:
            require((score, policy) == (base[a], base[p]), f"changed {a}")
        else:
            archive[a] = seen.get(policy, f"{score}:{policy}")
        row[a], row[p] = score, policy
        seen.setdefault(policy, a)
    row["traces"] = archive["traces"] = data["traces"]
    return row, archive


def losses(rows, arm):
    return {x["seed"] for x in rows if x[arm] - x["AP"] < -TOL}


def seeds(values):
    return " ".join(map(str, sorted(values)))


def panel(task, first, rows, out):
    key = {"task": task, "first": first}
    summary = key | {k: rows[0][k] for k in (*FIXED, "coverage")}
    for k in (*WORK, "edges", *ARMS):
        summary[k] = fmean(r[k] for r in rows)
    for k in ERRORS:
        summary[k] = max(r[k] for r in rows)
    for k in COUNTS:
        summary[k] = sum(r[k] for r in rows)
    summary["mean_weight"] = fmean(r["weight"] / r["roots"] for r in rows)
    summary["changed_fits"] = sum(r["changes"] > 0 for r in rows)
    deltas = {}
    for a, b in PAIRS:
        values = [r[a] - r[b] for r in rows]
        losing = seeds(r["seed"] for r, v in zip(rows, values, strict=True) if v < -TOL)
        deltas[a, b] = summarize(key | {"arm": a, "base": b}, values, out["pairs"])
        out["pairs"][-1]["losing_seeds"] = losing
    tests = screen(deltas["MD", "MP"], deltas["MD", "AP"], deltas["MP", "AP"])
    original = losses(rows, "MP")
    changed = losses(rows, "MD")
    summary.update(
        avoided=len(original - changed),
        new=len(changed - original),
        avoided_seeds=seeds(original - changed),
        new_seeds=seeds(changed - original),
    )
    if first in FRESH:
        summary.update(tests)
        summary["pass"] = all(tests.values())
    else:
        summary.update(dict.fromkeys((*tests, "pass"), ""))
    out["panels"].append(summary)


def audit(root, folder, logs, save, fit):
    meta = {(x["task"], int(x["first"])): x for x in records(root / "cross/panels.csv")}
    choices = {
        (int(x["seed"]), int(x["state"])): x
        for x in records(root / "readout/choices.csv")
        if x["rule"] == "M"
    }
    require(len(choices) == 148, "missing diagnostic roots")
    out = {"panels": [], "pairs": []}
    detail = None
    for name, starts in [
        ("original", OLD),
        *((name, [first]) for first, name in FRESH.items()),
    ]:
        raw = load(logs / f"{name}.log", starts) if logs else {}
        for first in starts:
            for task in TASKS:
                table = f"rows-{task.lower()}-{first}.csv"
                control = meta[task, first if first in cross.ALL else min(cross.ALL)]
                prior = controls(root, table, task, first, control)
                saved = records(folder / table) if not logs else [None] * N
                rows = []
                out[table] = []
                for seed, base, stored in zip(
                    range(first, first + N), prior, saved, strict=True
                ):
                    data = raw.pop((task, seed)) if logs else stored
                    try:
                        row, compact = decode(task, seed, control, base, data, not logs)
                        evidence = verify(task, row, choices)
                    except (ValueError, KeyError) as e:
                        raise ValueError(f"{task} {seed}: {e}") from e
                    rows.append(row)
                    out[table].append(compact)
                    if fit == (task, seed):
                        detail = {"task": task, **row, "traces": evidence}
                panel(task, first, rows, out)
        require(not raw, "unexpected raw fits")
    require(not fit or detail is not None, "unknown fit")
    if save:
        folder.mkdir()
    for name, rows in out.items():
        path = folder / (name if name.endswith(".csv") else name + ".csv")
        if save:
            with path.open("x", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            expected = [{k: str(v) for k, v in row.items()} for row in rows]
            require(records(path) == expected, f"mismatch in {path.name}")
    if fit:
        print(json.dumps(detail, indent=2, allow_nan=False))
    else:
        print(
            "Verified 6144 fits, 36864 reset returns, and every change from mixed play."
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="parent of the cross and readout archives")
    cli.add_argument("folder", type=Path, help="response archive")
    cli.add_argument(
        "--fit",
        nargs=2,
        metavar=("TASK", "SEED"),
        help="print a fit with its action records",
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--save", metavar="LOGS", type=Path, help="create an archive from Rust logs"
    )
    group.add_argument(
        "--replay", metavar="LOGS", type=Path, help="compare all fields to Rust logs"
    )
    args = cli.parse_args()
    audit(
        args.root,
        args.folder,
        args.save or args.replay,
        bool(args.save),
        (args.fit[0], int(args.fit[1])) if args.fit else None,
    )
