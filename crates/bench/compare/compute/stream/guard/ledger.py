# usage: python3 -BS ledger.py --records DIRECTORY [--calibration] [--seeds FILE]
"""Report distinct collection costs or recheck fixed choices before opening new panels."""

import argparse
import json
from pathlib import Path

import review
from design import DIR, PANELS, blocks
from inspect_runs import ALL_READS, confirmed
from records import BUDGETS, TASKS, canonical, checkpoints, require, verify
from tables import table


def work(seeds):
    fits = seeds * len(TASKS)
    updates = fits * max(BUDGETS)
    rows = seeds * max(BUDGETS) * sum(TASKS.values())
    probes = len(ALL_READS)
    # The full CPU driver evaluates 14 online means and the direct formula at each budget.
    averaged = len(BUDGETS) * (14 + 1)
    scored = sum(len(checkpoints(end)) + 15 + 1 for end in BUDGETS)
    retained = probes + len(BUDGETS) * 10
    return (
        seeds,
        seeds // 2,
        fits,
        updates,
        rows,
        probes * fits,
        averaged * fits,
        (probes + averaged) * fits,
        scored * fits,
        retained * fits,
    )


def costs(folder):
    review.check(folder, False)
    rows = []
    for name, count in PANELS.items():
        info = json.loads((folder / f"{name}-cost.json").read_bytes())
        size = (folder / f"{name}.jsonl.xz").stat().st_size
        rows.append(
            (
                name,
                *work(count),
                info["jobs"],
                info["wall_s"],
                info["worker_s"],
                info["controller_s"],
                size,
            )
        )
    return table(
        "panel seeds pairs fits updates training_rows probes averaged_calls outside_training_calls "
        "scored_policies stored_scores jobs wall_s worker_cpu_s controller_cpu_s compressed_bytes",
        rows,
    )


def calibration(folder, seed_file):
    verify(DIR / "collector.sha256", DIR)
    verify(DIR / "picks.sha256", DIR)
    choices = canonical(confirmed(folder, blocks(seed_file)))
    require(
        choices == (DIR / "picks.json").read_bytes(), "fixed choices do not reproduce"
    )
    return choices.decode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS ledger.py --records DIRECTORY [--calibration] [--seeds FILE]",
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=DIR / "seeds.tsv")
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="only open development and validation data",
    )
    args = parser.parse_args()
    output = (
        calibration(args.records, args.seeds)
        if args.calibration
        else costs(args.records)
    )
    print(output, end="")
