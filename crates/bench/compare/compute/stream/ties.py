# usage: python3 -BS ties.py --records DIRECTORY [--worker FILE] [--retrained]
"""Verify the post hoc replacement of floating-point threshold comparisons by integer counts."""

import argparse
import hashlib
import json
import lzma
import resource
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path

import audit
import collect
import integer
import review
from intervals import counts
from records import (
    BUDGETS,
    HERE,
    LOSSES,
    PANELS,
    TASKS,
    canonical,
    cases,
    digest,
    manifest,
    packed,
    require,
    seeds,
    verify,
)
from tables import table

NAMES = ("stable", "exchange_stable")
SUPPLEMENT = ("cases.jsonl.xz", "cost.json")
SUFFIX = {2: "swa2", 3: "swa3", 5: "swa5", 7: "swa7", 9: "uniform"}


@dataclass(frozen=True)
class Change:
    task: str
    loss: str
    end: int
    side: int
    name: str
    trace: list

    @property
    def count(self):
        return int(self.trace[-1][1])

    def window(self, group):
        return group[self.task]["trials"][self.loss][self.side][BUDGETS.index(self.end)]

    def row(self, group):
        return self.window(group)["averages"][self.name]

    def key(self):
        return f"{self.task}.{self.loss}.{self.end}.{self.side}.{self.name}"


def exact(points):
    """Accumulate integer counts directly. A mathematical tie retains the current model."""
    total = 0
    trace = [[1.0, 1.0]]
    for i, (a, b) in enumerate(pairwise(points)):
        changes, _ = audit.reversal(a, b)
        mass = 1.0 if i * changes > total else 1.0 + trace[-1][1]
        total += changes
        trace.append([1.0, mass])
    return trace


def modifications(group):
    for task, pair in group.items():
        for loss, end, side in product(LOSSES, BUDGETS, (0, 1)):
            windows = [x[BUDGETS.index(end)] for x in pair["trials"][loss]]
            menus = [m for m in pair["inputs"][side]["legal"] if m]
            points = [
                audit.decode(f["q"], menus) for f in windows[side]["checkpoints"][:9]
            ]
            trace = exact(points)
            for index, name in ((side, "stable"), (1 - side, "exchange_stable")):
                original = windows[index]["averages"][name]["trace"]
                if original != trace:
                    yield Change(task, loss, end, index, name, trace)


def available(change, group):
    window = change.window(group)
    if change.count == 1:
        return window["checkpoints"][8]
    averages = window["averages"]
    if change.count in SUFFIX:
        return averages[SUFFIX[change.count]]
    for name in NAMES:
        row = averages[name]
        if row["trace"][-1][1] == change.count:
            return row
    return None


def outcome(group, change, row):
    task = change.task
    info = group[task]["inputs"][change.side]
    _, live, truth = audit.oracle(task)
    menus = [info["legal"][s] for s in live]
    targets = [[truth[s][a] for a in info["legal"][s]] for s in live]
    q = audit.decode(row["q"], menus)
    return audit.policy(task, menus, targets, q, row["quality"])


def changed_length(change, group):
    return change.count != change.row(group)["trace"][-1][1]


def shorten(row):
    return {k: row[k] for k in ("q", "projections", "quality")}


def recover(entries, group, delta, results):
    require(
        {c.key() for c in entries if available(c, group) is None} == set(delta),
        "incorrect supplemental coverage",
    )
    updates = {}
    for change in entries:
        existing = available(change, group)
        new = shorten(existing) if existing else delta[change.key()]
        require(
            set(new) == {"q", "projections", "quality"},
            "invalid supplemental observation",
        )
        current = change.row(group)
        if changed_length(change, group):
            frame = change.window(group)["checkpoints"][:9]
            audit.projections(
                frame[-change.count :], new, [1 / change.count] * change.count
            )
            before = outcome(group, change, current)
            after = outcome(group, change, new)
            results[change.task, change.loss, change.end, change.name].append(
                (
                    int(existing is not None),
                    int(before.actions != after.actions),
                    after.mean - before.mean,
                )
            )
        updates[change.key()] = new
    # Apply updates only after computing all dependencies. An old partner window can supply a missing suffix.
    for change in entries:
        row = change.row(group)
        row.update(updates[change.key()])
        row["trace"] = change.trace


def signature(group):
    return hashlib.sha256(canonical(group)).hexdigest()


def comparison(root, worker, stream):
    folder = root / "main"
    bases = seeds(HERE / "seeds.tsv")
    plan = json.loads((folder / "development.json").read_bytes())
    tables = packed(plan["tables"])
    results = defaultdict(list)
    total = 0
    for panel in ("a", "b"):
        pairs = iter(cases(folder, panel, bases))
        first, second = bases[panel]
        for offset in range(1, PANELS[panel] + 1, 2):
            group = dict(next(pairs) for _ in TASKS)
            entries = list(modifications(group))
            if not any(changed_length(change, group) for change in entries):
                continue
            total += 1
            old = signature(group)
            if worker:
                raw = collect.one(worker, first + offset, second + offset, tables)
                replay = dict(
                    zip(TASKS, map(json.loads, raw.splitlines()), strict=True)
                )
                delta = {
                    c.key(): shorten(c.row(replay))
                    for c in entries
                    if available(c, group) is None
                }
                expected = {
                    "panel": panel,
                    "offset": offset,
                    "original": old,
                    "replay": signature(replay),
                    "new": delta,
                }
                stream.write(canonical(expected))
            else:
                expected = json.loads(stream.readline())
                require(
                    (expected["panel"], expected["offset"], expected["original"])
                    == (panel, offset, old),
                    "supplement linkage",
                )
            recover(entries, group, expected["new"], results)
            require(
                signature(group) == expected["replay"],
                "unexpected change outside the integer predicate",
            )
        require(next(pairs, None) is None, "unexpected pair")
    if not worker:
        require(not stream.read(1), "extra supplemental pair")
    return total, results


def report(results):
    rows = []
    for key in product(TASKS, LOSSES, BUDGETS, NAMES):
        values = results[key]
        deltas = [v for _, _, v in values]
        n = PANELS["a"] + PANELS["b"]
        deltas.extend([0.0] * (n - len(values)))
        rows.append(
            (
                *key,
                n,
                len(values),
                sum(x for x, _, _ in values),
                sum(x for _, x, _ in values),
                sum(deltas) / n,
                *counts(deltas),
            )
        )
    return table(
        "task loss end method seeds changed_windows existing changed_policies mean_delta wins ties losses worst",
        rows,
    )


def run(root, worker, retrained):
    review.check(root / "main", retrained)
    verify(HERE / "sensitivity.sha256", HERE)
    directory = root / "ties"
    version = hashlib.sha256(integer.variant()).hexdigest()
    payload = directory / "cases.jsonl.xz"
    cost = directory / "cost.json"
    if worker:
        require(
            digest(worker.parent / "bench/stream/average.rs") == version,
            "wrong variant",
        )
        directory.mkdir(exist_ok=False)
        start = time.monotonic()
        cpu = time.process_time()
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        with lzma.open(payload, "xb", preset=1) as stream:
            pairs, results = comparison(root, worker, stream)
        final = resource.getrusage(resource.RUSAGE_CHILDREN)
        metadata = collect.machine() | {
            "changed_source": version,
            "worker": digest(worker),
            "pairs": pairs,
            "fits": pairs * 18,
            "payload": digest(payload),
            "wall_s": time.monotonic() - start,
            "controller_s": time.process_time() - cpu,
            "worker_s": final.ru_utime
            + final.ru_stime
            - usage.ru_utime
            - usage.ru_stime,
        }
        with cost.open("xb") as out:
            out.write(canonical(metadata))
    else:
        require(
            {p.name for p in directory.iterdir()} == set(SUPPLEMENT),
            "incomplete supplement",
        )
        if not retrained:
            require(
                manifest(directory, SUPPLEMENT) == (HERE / "ties.sha256").read_text(),
                "supplement hash",
            )
        metadata = json.loads(cost.read_bytes())
        require(
            metadata["changed_source"] == version
            and metadata["payload"] == digest(payload),
            "wrong experiment",
        )
        with lzma.open(payload, "rb") as stream:
            pairs, results = comparison(root, None, stream)
        require(
            (pairs, pairs * 18) == (metadata["pairs"], metadata["fits"]), "run count"
        )
    return report(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS ties.py --records DIRECTORY [--worker FILE] [--retrained]",
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--worker",
        type=Path,
        help="retrain affected pairs and store supplemental observations",
    )
    parser.add_argument("--retrained", action="store_true", help="use new run metadata")
    args = parser.parse_args()
    print(
        run(
            args.records,
            args.worker.resolve(strict=True) if args.worker else None,
            args.retrained,
        ),
        end="",
    )
