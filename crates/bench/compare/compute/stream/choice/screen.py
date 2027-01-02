# usage: python3 -BS screen.py --records DIRECTORY [--guard RECORDS] [--seeds FILE] [--retrained]
"""Validate only the two calibration panels. Count nonzero cases without screening the direction."""

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verify
from experiment import (
    BLIND,
    CALIBRATION,
    DIR,
    GUARD,
    PANELS,
    TOLERANCE,
    prior_hashes,
    reveal,
    validate_sources,
)
from records import BUDGETS, TASKS, digest, require
from tables import table

TIMES = {
    "table_ns",
    "train_ns",
    "shared_exports_ns",
    "exports_ns",
    "updates_ns",
    "forward_ns",
    "greedy_ns",
    "split_ns",
    "pooled_ns",
    "tabular_ns",
}
NO_TRAINING = {
    "train_ns",
    "shared_exports_ns",
    "exports_ns",
    "updates_ns",
    "forward_ns",
}


def check(folder, guard, panels, retrained):
    require(folder.is_dir(), f"missing choice records directory {folder}")
    validate_sources()
    hashes = prior_hashes(guard, retrained)
    ids = set()
    for name in panels:
        info = json.loads((folder / f"{name}-cost.json").read_bytes())
        require(
            info["panel"] == name
            and info["seeds"] == PANELS[name]
            and info["jobs"] >= 1
            and info["guard"] == hashes
            and info["sha256"] == digest(folder / f"{name}.jsonl.xz"),
            "wrong panel inputs or size",
        )
        require(
            info["source"] == (DIR / "worker.sha256").read_text().split()[0]
            and info["collector"] == digest(DIR / "collector.sha256")
            and info["analysis"]
            == (digest(DIR / "analysis.sha256") if name in BLIND else None),
            "source drift",
        )
        ids.add(info["worker"])
        require(
            all(
                math.isfinite(info[k]) and info[k] > 0
                for k in ("wall_s", "worker_s", "controller_s", "peak_child_kib")
            ),
            "invalid panel costs",
        )
        for task, end in product(TASKS, BUDGETS):
            key = f"{task}.{end}"
            timings = info["sums_ns"][key]
            memory = info["peak_bytes"][key]
            require(
                set(timings) == TIMES
                and all(type(x) is int and x >= 0 for x in timings.values())
                and {k for k, v in timings.items() if v == 0}
                == (NO_TRAINING if name in CALIBRATION else set())
                and memory["table_bytes"] > 0
                and (memory["average_bytes"] == 0) == (name in CALIBRATION),
                "missing component measurements",
            )
    require(len(ids) == 1, "different workers within the panels")


def tuned_threshold(advantages, count):
    options = [TOLERANCE, *sorted({x for x in advantages if x > TOLERANCE})]

    def switches(threshold):
        return sum(x > threshold for x in advantages)

    chosen = min(options, key=lambda t: (abs(switches(t) - count), -t))
    return chosen, switches(chosen)


def qualifies(cells):
    return len({task for task, _ in cells}) >= 2 and {end for _, end in cells} == set(
        BUDGETS
    )


def variation(runs):
    rows = []
    eligible = []
    cutoffs = {}
    for key in product(TASKS, BUDGETS):
        group = runs[key]
        require(len(group) == sum(CALIBRATION.values()), "calibration size")
        outcomes = [
            abs(r.outcomes[r.names["choice"]].mean - r.outcomes[r.names["fixed"]].mean)
            > TOLERANCE
            for r in group
        ]
        affected = sum(
            a or b for a, b in zip(outcomes[::2], outcomes[1::2], strict=True)
        )
        if affected >= 6:
            eligible.append(key)
        switched = sum(r.names["choice"] != r.names["fixed"] for r in group)
        pooled = sum(r.names["pooled"] != r.names["fixed"] for r in group)
        cutoff, matched = tuned_threshold([r.advantage for r in group], switched)
        cutoffs[key] = cutoff
        rows.append(
            (
                *key,
                len(group) // 2,
                affected,
                switched,
                pooled,
                cutoff.hex(),
                matched,
                int(affected >= 6),
            )
        )
    rows.append(
        ("all", "both", "na", "na", "na", "na", "na", "na", int(qualifies(eligible)))
    )
    return table(
        "task end pairs nonzero choice_switches pooled_switches threshold matched_switches eligible",
        rows,
    ), cutoffs


def screening(folder, guard, bases, retrained):
    check(folder, guard, CALIBRATION, retrained)
    confirmed = subprocess.check_output(
        [
            sys.executable,
            "-BS",
            GUARD / "ledger.py",
            "--calibration",
            "--records",
            guard,
        ]
    )
    require(confirmed == (GUARD / "picks.json").read_bytes(), "different tuned choices")
    grouped = defaultdict(list)
    for name in CALIBRATION:
        for key, window in verify.verified(folder, guard, name, bases).items():
            grouped[key].extend(window)
    return variation(grouped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--guard", type=Path)
    parser.add_argument("--seeds", type=Path, default=DIR / "seeds.tsv")
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    output, _ = screening(
        args.records,
        args.guard or args.records.parent / "guard",
        reveal(args.seeds),
        args.retrained,
    )
    print(output, end="")
