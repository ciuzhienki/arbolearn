"""Verify every draw and readout, then evaluate the same policies under three laws."""

import csv
import hashlib
import json
import lzma
import sys
from collections import defaultdict
from itertools import product

import panels
from calibration import HERE, SUPPORT, cohort, controls, evidence
from laws import LAWS, score
from measures import Meter
from records import BUDGETS, FIXED, digest, manifest, require, verify
from tables import table

TASKS = cohort.TASKS
PROPOSALS = ("U", "EMA")
CONTROLS = ("Final", "Single", "Fixed", "Grid", "Plan")
ARMS = PROPOSALS + CONTROLS
FILES = ("a.jsonl.xz", "b.jsonl.xz", "run.json")
FROZEN = ("collector.sha256", "protocol.md")


def recipes():
    with (HERE / "single.tsv").open() as f:
        singles = {}
        for row in csv.DictReader(f, delimiter="\t"):
            if row["chosen"] == "1":
                key = row["task"], int(row["horizon"])
                require(key not in singles, "duplicate choice")
                singles[key] = row["read"]
    result = {}
    for key, record in controls().items():
        task, end = key
        idx = list(TASKS).index(task)
        anchor = panels.ANCHORS[idx][BUDGETS.index(end)]
        require(record["fixed"] == FIXED[anchor] + "/1", "anchor changed")
        result[key] = dict(
            zip(
                ARMS,
                (
                    "uniform/1",
                    "ema4/1",
                    "read9/1",
                    singles[key],
                    record["fixed"],
                    record["grid"],
                    record["planner"],
                ),
                strict=True,
            )
        )
    return result


def verify_seeds():
    path = HERE / "seeds.tsv"
    verify(HERE / "commitment.sha256", HERE)
    pairs = panels.seeds(path)
    occupied = set()
    for folder in (
        SUPPORT.parent,
        SUPPORT.parent / "guard",
        SUPPORT.parent / "choice",
        SUPPORT,
        SUPPORT.parent / "menu",
    ):
        verify(folder / "commitment.sha256", folder)
        for line in (folder / "seeds.tsv").read_text().splitlines():
            occupied.update(int(n) % 10**15 // 10000 for n in line.split()[1:3])
    require(
        all(
            seed // 10000 not in occupied
            for group in pairs.values()
            for pair in group
            for seed in pair
        ),
        "reused seed block",
    )
    return pairs


def inventory(folder, retrained):
    names = sorted(FILES if retrained else FILES + FROZEN)
    require(sorted(p.name for p in folder.iterdir()) == names, "wrong file list")
    actual = manifest(folder, names)
    if not retrained:
        require(
            actual == (HERE / "records.sha256").read_text(),
            "measurement digest changed",
        )
        entries = (HERE / "collector.sha256").read_text().splitlines()
        inputs = [entry.split("  ")[1] for entry in entries]
        registered = "".join(
            manifest(folder if name == "protocol.md" else HERE, [name])
            for name in inputs
        )
        require(
            registered == (folder / "collector.sha256").read_text(),
            "changed registration inputs",
        )
    return actual


def measure(folder, retrained=False):
    hashes = inventory(folder, retrained)
    verify(HERE / "collector.sha256", HERE)
    pairs = verify_seeds()
    run = json.loads((folder / "run.json").read_bytes())
    require(
        run["seeds"] == panels.SEEDS and set(run["panels"]) == set(pairs), "wrong run"
    )
    require(retrained or run["binary"] == panels.WORKER, "wrong worker")
    chosen = recipes()
    groups = defaultdict(list)
    clocks = []
    meters = Meter()
    for name, offsets in pairs.items():
        meta = run["panels"][name]
        path = folder / f"{name}.jsonl.xz"
        require(
            meta["sha256"] == digest(path)
            and meta["bytes"] == path.stat().st_size
            and meta["seeds"] == len(offsets),
            "panel mismatch",
        )
        raw = hashlib.sha256()
        with lzma.open(path) as f:
            for index, (line, pair) in enumerate(zip(f, offsets, strict=True), 1):
                raw.update(line)
                for task, row, anchors in zip(
                    TASKS, json.loads(line), panels.ANCHORS, strict=True
                ):
                    meters.add(task, row.pop("meters"))
                    cohort.identity(row, task, *pair)
                    for fit in evidence.inspect(task, row, anchors):
                        for law in LAWS[task]:
                            saved = {}
                            for arm, rule in chosen[task, fit.end].items():
                                if rule not in saved:
                                    saved[rule] = score(fit, rule, law)
                                groups[task, fit.end, law, arm].append(saved[rule])
                if index % 64 == 0:
                    print(
                        f"Checked {name} {index}/{len(offsets)}",
                        file=sys.stderr,
                        flush=True,
                    )
        require(raw.hexdigest() == meta["uncompressed"], "raw digest changed")
        clocks.append(
            (
                name,
                len(offsets),
                run["jobs"],
                meta["seconds"],
                meta["worker_cpu"],
                meta["controller_cpu"],
                meta["peak_kib"],
                meta["bytes"],
            )
        )
    require(
        hashes == inventory(folder, retrained), "measurements changed during evaluation"
    )
    require(
        len(groups) == len(TASKS) * len(BUDGETS) * 3 * len(ARMS)
        and all(len(values) == 512 for values in groups.values()),
        "incomplete groups",
    )
    costs = []
    for task, end in product(TASKS, BUDGETS):
        row = meters.result()[f"{task}.{end}"]
        costs.append(
            (
                task,
                end,
                512,
                TASKS[task] * end,
                *(
                    row[k] / 1e9
                    for k in (
                        "setup",
                        "train",
                        "table",
                        "exports",
                        "reads",
                        "updates",
                        "forward",
                        "mask",
                        "score",
                        "plan1",
                        "plan2",
                        "plan4",
                        "plan8",
                    )
                ),
                row["count_bytes"],
                row["table_bytes"],
                row["average_bytes"],
            )
        )
    return groups, {
        "panels.tsv": table(
            "panel seeds jobs wall_s worker_cpu_s controller_cpu_s peak_child_kib bytes",
            clocks,
        ),
        "costs.tsv": table(
            "task horizon fits samples_per_fit setup_s train_s table_s shared_exports_s single_forwards_s averages_s mean_forwards_s mask_s score_s plan1_s plan2_s plan4_s plan8_s count_bytes table_bytes averages_bytes",
            costs,
        ),
    }
