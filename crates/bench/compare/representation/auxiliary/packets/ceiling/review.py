"""Audit a slot-aware packet limit on replayed panels and two new panels."""

import sys
from collections import Counter
from functools import partial
from itertools import product
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[1]))
from evidence import STARTS, TASKS, panel, require, rewards, run, table
from packets import review as packets

NEW = {"confirmation": 46_000_000, "holdout": 47_000_000}
VERSIONS = ("Original", "Fixed")
ARMS = ("Pair", "Wide")
KEYS = tuple(
    (cap, f"{version} {arm}") for version in VERSIONS for cap, arm in packets.KEYS
)


def join(original, fixed):
    require(original["seed"] == fixed["seed"], "unpaired block")
    for key in packets.KEYS:
        cap, arm = key
        if cap is None or arm in ("Serial", "Split"):
            require(
                original["arms"][key] == fixed["arms"][key],
                ("changed control", original["task"], original["seed"], key),
            )
    arms = {
        (cap, f"{version} {arm}"): row
        for version, block in zip(VERSIONS, (original, fixed), strict=True)
        for (cap, arm), row in block["arms"].items()
    }
    return {"seed": original["seed"], "arms": arms}


def read(raw=None):
    def extra(version, name, start):
        stem = f"{version}-{name}"
        return panel(
            STUDY,
            start,
            partial(packets.validate, adapt_slots=version == "fixed"),
            Path(raw) / f"{stem}.jsonl" if raw else None,
            xz=True,
            name=stem,
        )

    previous = packets.read()
    data = {}
    for name, start in {**packets.PANELS, **NEW}.items():
        original = (
            previous[name] if name in previous else extra("original", name, start)
        )
        fixed = extra("fixed", name, start)
        data[name] = {
            task: [join(a, b) for a, b in zip(original[task], fixed[task], strict=True)]
            for task in TASKS
        }
    return data


def returns(data):
    for task, arm in product(TASKS, ARMS):
        original, fixed = (f"{v} {arm}" for v in VERSIONS)
        signs = set()
        for name, dataset in data.items():
            blocks = dataset[task]
            _, baseline = packets.paired(blocks, 32, original, "Original Serial")
            _, adjusted = packets.paired(blocks, 32, fixed, "Original Serial")
            sign, change = packets.paired(blocks, 32, fixed, original)
            decision = "-"
            if name in NEW:
                signs.add(sign)
                if name == "holdout":
                    decision = (
                        "Gain" if signs == {1} else "Loss" if signs == {-1} else "No"
                    )
            yield [
                f"{task} {arm}",
                name.title(),
                *baseline[:2],
                *adjusted[:2],
                *change,
                decision,
            ]


def rows(data):
    for task, arm in product(TASKS, ARMS):
        for name, dataset in data.items():
            yield f"{task} {arm}", arm, name.title(), dataset[task]


def summary(blocks, version, arm):
    runs = [b["arms"][32, f"{version} {arm}"] for b in blocks]
    steps = sum(sum(r["score"]["steps"]) for r in runs)
    _, predictions, calls, _, stops = packets.workload([r["audit"] for r in runs])
    _, fixed_rows, fixed_calls, _, _ = packets.workload(
        [r["fixed_audit"] for r in runs]
    )
    return (
        steps,
        predictions,
        calls,
        f"{calls / steps:.3f}",
        stops,
        fixed_rows,
        fixed_calls,
    )


def work(data):
    for name, arm, stage, blocks in rows(data):
        before, after = (summary(blocks, v, arm) for v in VERSIONS)
        yield [
            name,
            stage,
            *(f"{x} / {y}" for x, y in zip(before, after, strict=True)),
        ]


def leaders(row):
    best = max(row["visits"])
    return {i for i, n in enumerate(row["visits"]) if n == best}


def observations(data):
    """Count tie breaks only on roots where all three methods pay the same cost."""
    for name, arm, stage, blocks in rows(data):
        total = Counter()
        for block in blocks:
            methods = ("Original Serial", f"Original {arm}", f"Fixed {arm}")
            samples = [block["arms"][32, k]["fixed"] for k in methods]
            for serial, before, after in zip(*samples, strict=True):
                for field in ("q", "play", "value"):
                    total[field] += before[field] != after[field]
                if not (
                    before["predictions"]
                    == after["predictions"]
                    == serial["predictions"]
                ):
                    continue
                total["matched"] += 1
                best = leaders(serial)
                total["ties"] += len(best) > 1
                for version, row in zip(VERSIONS, (before, after), strict=True):
                    for field in ("q", "play"):
                        total[version, field] += row[field] != serial[field]
                    if len(best) > 1 and len(leaders(row)) == 1 and row["play"] in best:
                        total[version, "broken"] += 1
                        total[version, "flips"] += row["play"] != serial["play"]

        yield [
            name,
            stage,
            total["matched"],
            total["ties"],
            *(
                f"{total['Original', k]} / {total['Fixed', k]}"
                for k in ("broken", "flips", "q", "play")
            ),
            total["q"],
            total["play"],
            total["value"],
        ]


def tables(data):
    yield table(
        [
            "Search",
            "Panel",
            "Original − Serial ± SE",
            "Worse",
            "Fixed − Serial ± SE",
            "Worse",
            "Fixed − Original ± SE",
            "Worse",
            "Worst Δ",
            "Both New Panels",
        ],
        returns(data),
    )
    yield table(
        [
            "Search",
            "Panel",
            "Steps",
            "Predictions",
            "Calls",
            "Calls per Step",
            "Stops",
            "Observation Predictions",
            "Observation Calls",
        ],
        work(data),
    )
    yield table(
        [
            "Search",
            "Panel",
            "Matched",
            "Serial Ties",
            "Broken Ties",
            "Flips on Break",
            "Q vs Serial",
            "Play vs Serial",
            "Q Changed",
            "Play Changed",
            "Value Choice Changed",
        ],
        observations(data),
    )


def write_rows(data, out):
    fields = [f"{cap or 'Full'} {name}" for cap, name in KEYS]
    out.writerow(["panel", "task", "seed", "start", *fields])
    for name, dataset in data.items():
        for task, blocks in dataset.items():
            for block in blocks:
                for i in range(STARTS):
                    returns = [rewards(block["arms"][k])[i] for k in KEYS]
                    out.writerow([name, task, block["seed"], i, *returns])


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
