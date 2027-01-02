"""Audit post-search policy interventions against both original panels."""

import argparse
import csv
import itertools
import math
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from report import parse

PANELS = {31834000: "description", 31835000: "confirmation"}
TASKS = ("Lake", "Cliff", "Contracts")
GROUPS = ("restore", "add", "replace")
MODELS = ("true", "a", "ac")
SCORES = tuple(f"{model}{mask}" for model in MODELS for mask in range(8))
FIELDS = ("seed", "short", "base", "other_short", "other", "effects", *SCORES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def differences(row):
    result = {}
    for s, (short, base, other) in enumerate(
        zip(row["short"], row["base"], row["other"], strict=True)
    ):
        if base != other:
            require("x" not in (short, base, other), "changed a terminal state")
            result[s] = 1 if other == short else 2 if base == short else 4
    return result


def contributions(scores):
    # Equal weight for every order, including orders with an empty class.
    marginal = [[] for _ in GROUPS]
    for order in itertools.permutations(range(len(GROUPS))):
        added = 0
        for index in order:
            new = added | (1 << index)
            marginal[index].append(scores[new] - scores[added])
            added = new
    result = [statistics.fmean(column) for column in marginal]
    require(abs(sum(result) - scores[7] + scores[0]) < 1e-9, "incomplete effect")
    return result


def archive(source, output):
    output.mkdir()
    for first, experiment in PANELS.items():
        path = source / f"{experiment}.log"
        states, panels = {}, {}
        with path.open() as f:
            for line in f:
                if not line.startswith(("switch,", "effect,")):
                    continue
                kind, task, seed, *parts = line.strip().split(",")
                key = task, int(seed)
                if kind == "switch":
                    require(key not in panels, f"duplicate fit {key}")
                    panels[key] = dict(zip(SCORES, parts, strict=True))
                    states[key] = {}
                else:
                    s, group, visits, change = parts
                    require(int(s) not in states[key], f"duplicate effect {key}")
                    states[key][int(s)] = (int(group), visits, change)
        for meta, fits in parse(path, first):
            task = meta["task"]
            with (output / filename(task, first)).open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                writer.writeheader()
                for seed, fit in enumerate(fits, first):
                    row = {
                        "seed": seed,
                        "short": fit["A"]["policy8"],
                        "base": fit["A"]["policy128"],
                        "other_short": fit["MS"]["policy8"],
                        "other": fit["MS"]["policy128"],
                    }
                    data = states.pop((task, seed))
                    require(
                        {k: v[0] for k, v in data.items()} == differences(row),
                        "action classes do not agree",
                    )
                    row["effects"] = "|".join(
                        f"{s}:{visits}:{change}"
                        for s, (_, visits, change) in data.items()
                    )
                    writer.writerow(row | panels.pop((task, seed)))
        require(not panels and not states, "unmatched fits")


def filename(task, first):
    return f"changes-{task.lower()}-{first}.csv"


def valid_policy(task, policy):
    if task == "Contracts":
        return len(policy) == 9 and policy[0] in "01234567" and policy[1:] == "0" * 8
    mask = ".....x.x...xx..x" if task == "Lake" else "." * 37 + "x" * 11
    return len(policy) == len(mask) and all(
        value in ("x" if char == "x" else "0123")
        for char, value in zip(mask, policy, strict=True)
    )


def check(row, original, seed, *, task=None):
    require(int(row["seed"]) == int(original["seed"]) == seed, "wrong seed")
    baseline = row["base"]
    for field in ("short", "other_short", "other", "base"):
        policy = row[field]
        require(
            (task is None or valid_policy(task, policy))
            and len(baseline) == len(policy) > 0
            and all(x in "x0123456789" for x in policy)
            and all(
                (x == "x") == (y == "x") for x, y in zip(policy, baseline, strict=True)
            ),
            "invalid policy",
        )
    if task is not None:
        returns = {}
        for field, arm in zip(
            ("short", "other_short", "base", "other"),
            ("A_8", "MS_8", "A_128", "MS_128"),
            strict=True,
        ):
            value = float(original[arm])
            require(math.isfinite(value), "invalid reference")
            require(
                returns.setdefault(row[field], value) == value, "conflicting values"
            )
    changes = differences(row)
    effects = {}
    for item in row["effects"].split("|") if row["effects"] else ():
        index, visits, score = item.split(":")
        s, mass, gain = int(index), float(visits), float(score)
        require(s not in effects and s in changes, "invalid state")
        require(
            math.isfinite(mass)
            and math.isfinite(gain)
            and mass >= 0
            and (mass > 0 or gain == 0),
            "invalid exposure or effect",
        )
        effects[s] = (mass, gain)
    require(effects.keys() == changes.keys(), "incomplete state effects")
    # Each trajectory takes at most one action per decision, gamma = 0.9.
    require(math.fsum(m for m, _ in effects.values()) <= 10 + 1e-9, "excess visits")
    result = {"seed": seed, "states": effects, "counts": Counter(changes.values())}
    for model in MODELS:
        scores = [float(row[f"{model}{i}"]) for i in range(8)]
        require(all(map(math.isfinite, scores)), "invalid scores")
        for kind in (1, 2, 4):
            if kind not in changes.values():
                require(
                    all(scores[i | kind] == v for i, v in enumerate(scores)),
                    "empty intervention changed score",
                )
        if model == "true":
            for index, arm in ((0, "A_128"), (7, "MS_128")):
                require(
                    abs(scores[index] - float(original[arm])) < 1e-9, "wrong endpoint"
                )
            require(
                abs(math.fsum(v for _, v in effects.values()) - scores[7] + scores[0])
                < 1e-9,
                "unexplained difference",
            )
        result[model] = contributions(scores)
        result[model + "_change"] = scores[7] - scores[0]
    return result


def mean_se(xs):
    return [statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))]


def review(folder, original):
    for task, first in itertools.product(TASKS, PANELS):
        ref = original / f"scores-{task.lower()}-{first}.csv"
        with (folder / filename(task, first)).open() as panel, ref.open() as data:
            source = csv.DictReader(panel)
            require(tuple(source.fieldnames) == FIELDS, "unexpected schema")
            rows = [
                check(row, base, seed, task=task)
                for row, base, seed in zip(
                    source, csv.DictReader(data), range(first, first + 256), strict=True
                )
            ]
        yield task, first, rows


def summary(rows):
    out = {}
    for model in MODELS:
        for index, group in enumerate(GROUPS):
            out[f"{model}_{group}"] = mean_se([r[model][index] for r in rows])
        out[f"{model}_change"] = mean_se([r[model + "_change"] for r in rows])
    for i, name in enumerate(GROUPS):
        out[name + "_states"] = sum(r["counts"][1 << i] for r in rows)
        out[name + "_fits"] = sum(r["counts"][1 << i] > 0 for r in rows)
    for label, select in [("worst", min), ("best", max)]:
        entry = select(rows, key=lambda r: r["true_change"])
        out[label] = {k: v for k, v in entry.items() if k != "counts"}
    return out


def main():
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path, help="folder with original scores")
    cli.add_argument("folder", type=Path, help="folder with policy interventions")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--save", type=Path, help="extract from new Rust logs first")
    source.add_argument("--replay", type=Path, help="compare every field to Rust logs")
    args = cli.parse_args()
    if args.save:
        archive(args.save, args.folder)
    if args.replay:
        with tempfile.TemporaryDirectory() as d:
            rebuilt = Path(d) / "replay"
            archive(args.replay, rebuilt)
            for path in rebuilt.iterdir():
                require(
                    path.read_bytes() == (args.folder / path.name).read_bytes(),
                    f"replay mismatch in {path.name}",
                )
    result = {
        f"{task}-{first}": summary(rows)
        for task, first, rows in review(args.folder, args.original)
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
