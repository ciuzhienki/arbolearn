# usage: python3 -BS checks/diagnostics.py --records DIRECTORY [--write DIRECTORY]
"""Recheck the frozen decisions after separate post hoc numerical changes."""

import argparse
import csv
import json
import lzma
import math
import random
import sys
from array import array
from collections import defaultdict
from itertools import product
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace

CHECKS = Path(__file__).resolve().parent
sys.path.insert(0, str(CHECKS.parent))

import audit
import costs
import failures
import intervals
import review
import tables
import ties
from records import (
    ADAPTIVE,
    BUDGETS,
    EXCHANGED,
    HERE,
    HISTORICAL,
    LOSSES,
    PANELS,
    TABLES,
    TASKS,
    cases,
    preference,
    require,
    scope,
    seeds,
    verify,
)

TOLERANCE = 1e-10


def trimmed(deltas):
    return [x if abs(x) > TOLERANCE else 0.0 for x in deltas]


def shortlist(scores, names, size):
    """Treat scores within tolerance of the remaining maximum as tied at each selection."""
    pool = set(names)
    selected = []
    for _ in range(size):
        best = max(scores[name] for name in pool)
        winner = max(
            (name for name in pool if best - scores[name] <= TOLERANCE),
            key=preference,
        )
        selected.append(winner)
        pool.remove(winner)
    return selected


def changes(folder, bases):
    affected = defaultdict(int)
    for task, pair in cases(folder, "development", bases):
        group = {task: pair}
        for c in ties.modifications(group):
            if c.name == "stable" and ties.changed_length(c, group):
                affected[scope(c.task, c.loss, c.end)] += 1
    return affected


def selection(plan, final, affected):
    rows = []
    for task, loss, end in product(TASKS, LOSSES, BUDGETS):
        key = scope(task, loss, end)
        dev, valid = plan["means"][key], final["means"][key]
        for kind in ("checkpoint", "fixed"):
            names = [x for x in dev if x.isdecimal() or kind == "fixed"]
            scores = sorted((dev[n] for n in names), reverse=True)
            original = plan["finalists"][key][kind]
            chosen = final["winners"][key][kind]
            other = shortlist(dev, names, 2)
            first = shortlist(valid, other, 1)[0]
            a, b = original
            rows.append(
                (
                    task,
                    loss,
                    end,
                    kind,
                    a,
                    b,
                    scores[1] - scores[2],
                    chosen,
                    abs(valid[a] - valid[b]),
                    *other,
                    first,
                    int(set(original) != set(other)),
                    int(chosen != first),
                    affected[key],
                )
            )
    return tables.table(
        "task loss end kind first second dev_margin winner validation_margin "
        "tolerant_first tolerant_second tolerant_winner set_changed winner_changed "
        "development_stable_windows_changed",
        rows,
    )


def readings(group, winners):
    for task, pair in group.items():
        for side, windows in enumerate(pair["trials"]["huber"]):
            menus = [m for m in pair["inputs"][side]["legal"] if m]
            for end, window in zip(BUDGETS, windows, strict=True):
                key = scope(task, "huber", end)
                rows = {str(p["step"]): p for p in window["checkpoints"]}
                rows.update(window["averages"])
                names = {
                    "uniform",
                    *ADAPTIVE,
                    *EXCHANGED,
                    *TABLES,
                    str(HISTORICAL[task] * end // 1536),
                    *winners[key].values(),
                }
                outcomes = {}
                for name in sorted(names):
                    q = audit.decode(rows[name]["q"], menus)
                    decisions = bytes(
                        m[v.index(max(v))] for m, v in zip(menus, q, strict=True)
                    )
                    mean, start = audit.returns(task, decisions)
                    goal = audit.evaluate(decisions)[1][36] if task == "cliff" else None
                    outcomes[name] = SimpleNamespace(mean=mean, start=start, goal=goal)
                retained = int(window["averages"]["stable"]["trace"][-1][1])
                require(1 <= retained <= 9, "invalid stability mass")
                for method in ("stable", "exchange_stable"):
                    candidate = rows[method]
                    length = int(candidate["trace"][-1][1])
                    same = str(end) if length == 1 else ties.SUFFIX.get(length)
                    if same is not None:
                        require(
                            candidate["q"] == rows[same]["q"], "inconsistent suffix"
                        )
                yield key, SimpleNamespace(outcomes=outcomes, retained=retained)


def paired(folder, bases, winners, stream):
    nominal = defaultdict(list)
    integer = defaultdict(list)
    count = 0
    worst = failures.Cases()
    for panel in ("a", "b"):
        pairs = iter(cases(folder, panel, bases))
        for offset in range(1, PANELS[panel] + 1, 2):
            group = dict(next(pairs) for _ in TASKS)
            worst.observe(group, panel, offset)
            original = list(readings(group, winners))
            for key, row in original:
                nominal[key].append(row)
            entries = list(ties.modifications(group))
            if any(ties.changed_length(c, group) for c in entries):
                count += 1
                expected = json.loads(stream.readline())
                require(
                    (expected["panel"], expected["offset"], expected["original"])
                    == (panel, offset, ties.signature(group)),
                    "unmatched integer observation",
                )
                ties.recover(entries, group, expected["new"], defaultdict(list))
                require(ties.signature(group) == expected["replay"], "replay mismatch")
                original = readings(group, winners)
            for key, row in original:
                integer[key].append(row)
        require(next(pairs, None) is None, "extra results")
    require(not stream.read(1), "extra replay")
    raw, fixed = tables.primary(nominal, winners)
    exact, controls = tables.primary(integer, winners)
    require(fixed == controls, "changed comparison")
    return (
        raw,
        exact,
        count,
        worst.report(),
        failures.resets(nominal, winners),
        failures.starts(nominal, fixed),
    )


def flags(results):
    rows = []
    for scenario, by_method in results.items():
        for method in ("uniform", *ADAPTIVE):
            scores = by_method[method]
            expected = 18 if method in ADAPTIVE else 12
            require(len(scores) == expected, "incomplete decision")
            cleared = sum(pass_ for _, pass_ in scores)
            rows.append(
                (
                    scenario,
                    method,
                    expected,
                    sum(positive for positive, _ in scores),
                    cleared,
                    int(cleared == expected) if method in ADAPTIVE else "na",
                )
            )
    return tables.table("scenario method comparisons positive passes all_18", rows)


def resample(vectors, draws=intervals.BOOTSTRAP):
    """Compute both neighboring empirical percentiles from one shared set of draws."""
    rank = math.floor(intervals.TAIL * draws)
    n = len(next(iter(vectors)))
    require(
        rank >= 1 and n >= 2 and all(len(v) == n for v in vectors), "bootstrap size"
    )
    generator = random.Random(intervals.SEED)
    population = range(n)
    samples = [(v, array("d")) for v in vectors]
    for _ in range(draws):
        take = itemgetter(*generator.choices(population, k=n))
        for values, history in samples:
            history.append(sum(take(values)) / n)
    nominal, outer = {}, {}
    for vector, history in samples:
        ordered = sorted(history)
        nominal[vector] = (ordered[rank], ordered[-rank - 1])
        outer[vector] = (ordered[rank - 1], ordered[-rank])
    return nominal, outer


def evaluate(raw, exact):
    with (HERE / "summary.tsv").open() as source:
        reference = {
            (r["task"], int(r["end"]), r["method"], r["control"]): r
            for r in csv.DictReader(source, delimiter="\t")
        }
    require(raw.keys() == exact.keys() == reference.keys(), "different comparisons")
    scenarios = {
        "original": raw,
        "tolerance": {k: trimmed(d) for k, d in raw.items()},
        "integer": exact,
    }
    vectors = {
        tuple(intervals.clusters(d))
        for panel in scenarios.values()
        for d in panel.values()
    }
    bounds, outer = resample(vectors)
    results = defaultdict(lambda: defaultdict(list))
    rows = []
    for key, original in raw.items():
        task, _, method, _ = key
        ref = reference[key]
        tiny = sum(0 < abs(x) <= TOLERANCE for x in original)
        row = [*key, tiny]
        for scenario, observations in scenarios.items():
            values = observations[key]
            pair = tuple(intervals.clusters(values))
            stats = intervals.inference(values, tables.LIMIT[task], bounds[pair])
            if scenario == "original":
                fields = [
                    "delta_a",
                    "delta_b",
                    "delta",
                    "se",
                    "lower",
                    "upper",
                    "boot_low",
                    "boot_high",
                    "wins",
                    "ties",
                    "losses",
                    "worst",
                    "severe",
                    "clusters_severe",
                    "upper_risk",
                    "positive",
                    "passes",
                ]
                for field, value in zip(fields, stats, strict=True):
                    require(f"{value:.10g}" == ref[field], "primary inference changed")
                conservative = intervals.inference(
                    values, tables.LIMIT[task], outer[pair]
                )
                results["outer_rank"][method].append(conservative[-2:])
                row.extend([conservative[6], *conservative[-2:]])
            results[scenario][method].append(stats[-2:])
            row.extend(stats[i] for i in (2, 4, 6, 11, 12, 14, 15, 16))
        rows.append(row)
    fields = "delta lower boot_low worst severe upper_risk positive passes"
    header = " ".join(f"{s}_{f}" for s in scenarios for f in fields.split())
    prefix = "task end method control tiny outer_low outer_positive outer_passes "
    return flags(results), tables.table(prefix + header, rows)


def analyze(root):
    folder = root / "main"
    review.check(folder, False)
    verify(HERE / "sensitivity.sha256", HERE)
    directory = root / "ties"
    require(
        {p.name for p in directory.iterdir()} == set(ties.SUPPLEMENT),
        "incomplete supplement",
    )
    verify(HERE / "ties.sha256", directory)
    bases = seeds(HERE / "seeds.tsv")
    plan = json.loads((folder / "development.json").read_bytes())
    final = json.loads((folder / "validation.json").read_bytes())
    with lzma.open(directory / "cases.jsonl.xz", "rb") as stream:
        raw, exact, count, worst, reset, starts = paired(
            folder, bases, final["winners"], stream
        )
    require(
        count == json.loads((directory / "cost.json").read_bytes())["pairs"],
        "integer replay count",
    )
    gates, sensitivity = evaluate(raw, exact)
    return gates, {
        "robust.tsv": sensitivity,
        "selection.tsv": selection(plan, final, changes(folder, bases)),
        "costs.tsv": costs.matrix(),
        "panels.tsv": costs.panels(count),
        "failures.tsv": worst,
        "resets.tsv": reset,
        "starts.tsv": starts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS checks/diagnostics.py --records DIRECTORY [--write DIRECTORY]",
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--write", type=Path, help="place tables in a fresh directory")
    args = parser.parse_args()
    result, extras = analyze(args.records)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for filename, data in extras.items():
            (args.write / filename).write_text(data)
    else:
        for filename, data in extras.items():
            require((CHECKS / filename).read_text() == data, f"changed {filename}")
    print(result, end="")
