"""Audit dynamics corrections to frozen policy differences in both search panels."""

import argparse
import csv
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean

from effects import PANELS, TASKS, check, filename, mean_se, require

PAIRS = {
    "budget": ("short", "base", "A_8", "A_128"),
    "mix": ("base", "other", "A_128", "MS_128"),
}
FIELDS = ("a", "same", "changed", "same_abs", "changed_abs", "top", "delta")
C_FIELDS = ("c_top", "c_delta", "at_c")


def load(path):
    """Read sparse rows and preserve the policy strings that produced them."""
    data, policies = {}, {}
    with path.open() as source:
        for line in source:
            if not line.startswith(("arm,", "gap,", "delta,")):
                continue
            kind, task, number, name, *rest = line.strip().split(",")
            if kind == "arm" and name not in ("A", "MS"):
                continue
            key = (task, int(number), name)
            if kind == "arm":
                require(key not in policies, "duplicate policy")
                policies[key] = rest[-2:]
            elif kind == "gap":
                require(key not in data, "duplicate gap")
                data[key] = (tuple(map(float, rest)), {})
            else:
                index, actual, held = rest
                state = int(index)
                require(
                    key in data and state not in data[key][1],
                    "orphan or duplicate delta",
                )
                data[key][1][state] = (float(actual), float(held))
    return data, policies


def largest(states, column):
    # Rank only the requested column. The truth cannot break ties for C.
    return min(
        (s for s, row in states.items() if row[column] != 0),
        key=lambda s: (-abs(states[s][column]), s),
        default=-1,
    )


def reduce_pair(old, new, actual, data, *, budget):
    (expected, truth, held), states = data
    require(all(map(isfinite, (expected, truth, held))), "invalid model return")
    require(abs(truth - actual) < 1e-9, "wrong original score")
    for s, values in states.items():
        require(0 <= s < len(old) and "x" not in (old[s], new[s]), "invalid state")
        require(all(map(isfinite, values)), "invalid delta")
    for i, score in enumerate((truth, held)):
        correction = fsum(row[i] for row in states.values())
        require(abs(score - expected - correction) < 1e-9, "unexplained model error")
    result = {"a": expected}
    for kind in ("same", "changed"):
        xs = [
            row[0]
            for s, row in states.items()
            if (old[s] == new[s]) == (kind == "same")
        ]
        result[kind] = fsum(xs)
        result[kind + "_abs"] = fsum(map(abs, xs))
    top = largest(states, 0)
    result.update(top=top, delta=states[top][0] if top >= 0 else 0)
    if budget:
        chosen = largest(states, 1)
        value, proxy = states[chosen] if chosen >= 0 else (0, 0)
        result.update(c_top=chosen, c_delta=proxy, at_c=value)
    return result


def verify_pair(old, new, actual, row, *, budget):
    require(all(map(isfinite, row.values())), "nonfinite archive")
    same = {i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a == b != "x"}
    changed = {i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b}
    active = same | changed
    require(
        abs(row["same"] + row["changed"] + row["a"] - actual) < 1e-9, "wrong correction"
    )
    for name, indices in (("same", same), ("changed", changed)):
        amount = row[name + "_abs"]
        require(amount >= abs(row[name]), "inconsistent absolute mass")
        require(
            amount <= len(indices) * abs(row["delta"]) + 1e-12, "impossible maximum"
        )
        if not indices or not changed:
            require(amount == 0, "effect on empty group")
    for state, value in [("top", "delta")] + ([("c_top", "c_delta")] if budget else []):
        valid = row[state] in active if row[value] != 0 else row[state] == -1
        require(valid and (changed or row[state] == -1), "invalid dominant state")
    selected = {row["top"]: row["delta"]}
    if budget:
        require(abs(row["at_c"]) <= abs(row["delta"]), "C exceeds oracle")
        if row["c_top"] == -1:
            require(row["at_c"] == 0, "abstention received credit")
        if row["c_top"] == row["top"]:
            require(row["at_c"] == row["delta"], "same row differs")
        selected[row["c_top"]] = row["at_c"]
    # Even when the remaining rows cancel, a selected row must fit both
    # the positive and negative mass implied by its group's two totals.
    for name, indices in (("same", same), ("changed", changed)):
        known = [v for s, v in selected.items() if s in indices]
        remainder = row[name + "_abs"] - fsum(map(abs, known))
        require(
            abs(row[name] - fsum(known)) <= remainder + 1e-12, "wrong selected mass"
        )
        if len(indices) == len(known) or row["top"] == -1:
            require(remainder == 0, "unassigned mass")


def panel(root, task, first):
    with (
        (root / "changes" / filename(task, first)).open() as f,
        (root / f"scores-{task.lower()}-{first}.csv").open() as g,
    ):
        for frozen, score, seed in zip(
            csv.DictReader(f), csv.DictReader(g), range(first, first + 256), strict=True
        ):
            check(frozen, score, seed, task=task)
            yield seed, frozen, score


def run_panel(root, task, first, source, path, save):
    # One wide record per paired fit, with no repeated policies or true scores.
    fields = {name: FIELDS + (C_FIELDS if name == "budget" else ()) for name in PAIRS}
    names = ["seed", *(f"{name}_{k}" for name, keys in fields.items() for k in keys)]
    stored = []
    if not save:
        with path.open() as f:
            reader = csv.DictReader(f)
            require(reader.fieldnames == names, "wrong archive schema")
            stored = list(reader)
        require(len(stored) == 256, "incomplete panel")
    results = {k: [] for k in PAIRS}
    for seed, frozen, scores in panel(root, task, first):
        record = {"seed": str(seed)} if save else stored[seed - first]
        require(None not in record and int(record["seed"]) == seed, "invalid row")
        if source:
            data, policies = source
            for arm, lo, hi in (("A", "short", "base"), ("MS", "other_short", "other")):
                require(
                    policies.pop((task, seed, arm)) == [frozen[lo], frozen[hi]],
                    "policy mismatch",
                )
        for name, (lo, hi, p, q) in PAIRS.items():
            budget = name == "budget"
            old, new = frozen[lo], frozen[hi]
            actual = float(scores[q]) - float(scores[p])
            if source:
                rebuilt = reduce_pair(
                    old, new, actual, data.pop((task, seed, name)), budget=budget
                )
                for k in fields[name]:
                    key = name + "_" + k
                    encoded = str(rebuilt[k] or 0)
                    if save:
                        record[key] = encoded
                    else:
                        require(
                            record[key] == encoded,
                            f"replay mismatch {task} {seed} {key}",
                        )
            row = {
                k: (int if k.endswith("top") else float)(record[name + "_" + k])
                for k in fields[name]
            }
            verify_pair(old, new, actual, row, budget=budget)
            if not budget:
                require(
                    abs(row["a"] - float(frozen["a7"]) + float(frozen["a0"])) < 1e-9,
                    "wrong A gap",
                )
            results[name].append(
                row | {"seed": seed, "actual": actual, "net": actual - row["a"]}
            )
        if save:
            stored.append(record)
    if save:
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
            writer.writeheader()
            writer.writerows(stored)
    return {name: summary(rows) for name, rows in results.items()}


def share(xs, totals):
    """Ratio of totals with a first-order standard error across paired fits."""
    if not fsum(totals):
        return None
    ratio = fsum(xs) / fsum(totals)
    residuals = [x - ratio * total for x, total in zip(xs, totals, strict=True)]
    return [ratio, mean_se(residuals)[1] / fmean(totals)]


def summary(rows):
    totals = [x["same_abs"] + x["changed_abs"] for x in rows]
    stats = {
        k: mean_se([x[k] for x in rows])
        for k in ("actual", "a", "net", "same", "changed", "same_abs", "changed_abs")
    }
    for k in ("same_abs", "delta", "at_c"):
        if k in rows[0]:
            stats[k + "_share"] = share([abs(x[k]) for x in rows], totals)
    stats["losses"] = sum(x["actual"] < -1e-9 for x in rows)
    stats["largest"] = max(rows, key=lambda x: abs(x["net"]))
    stats["worst"] = min(rows, key=lambda x: x["actual"])
    if fsum(totals):
        peak = totals.index(max(totals))
        stats["peak_fit"] = [rows[peak]["seed"], totals[peak] / fsum(totals)]
    if "at_c" in rows[0]:
        stats["missed"] = max(rows, key=lambda x: abs(x["delta"]) - abs(x["at_c"]))
        stats["abstain_nonzero"] = sum(x["c_top"] < 0 <= x["top"] for x in rows)
    return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="parent of changes and dynamics")
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--save", type=Path, help="write a new dynamics folder from Rust logs"
    )
    source.add_argument(
        "--replay", type=Path, help="compare archived fields against Rust logs"
    )
    args = cli.parse_args()
    folder = args.root / "dynamics"
    if args.save:
        folder.mkdir()
    result = {}
    logs = args.save or args.replay
    for first, experiment in PANELS.items():
        data = load(logs / f"{experiment}.log") if logs else None
        for task in TASKS:
            path = folder / f"rows-{task.lower()}-{first}.csv"
            result[f"{task}-{first}"] = run_panel(
                args.root, task, first, data, path, bool(args.save)
            )
        if data:
            require(not any(data), "unmatched policies or gaps")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
