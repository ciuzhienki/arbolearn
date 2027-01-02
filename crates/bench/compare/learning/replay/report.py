"""Recompute held-out Double DQN comparisons from archived Rust records."""

import argparse
import json
import sys

import fits
import handoffs
import records
import steps


def summaries():
    ab = {k: records.read_fit(k) for k in ("pilot", "a", "b")}
    cd = {k: records.read_step(k) for k in ("pilot", "c", "d")}
    endings = records.boundaries(cd["pilot"] + cd["c"] + cd["d"])
    ab["pooled"] = ab["a"] + ab["b"]
    cd["pooled"] = cd["c"] + cd["d"]
    tables = {
        "training": {k: fits.summarize(v) for k, v in ab.items()},
        "execution": {k: steps.solve(v) for k, v in cd.items()},
        "handoffs": handoffs.compare(cd["pooled"]),
        "cartpole": [
            steps.causal(row, endings)
            for row in cd["pooled"]
            if row["task"] == "cartpole"
        ],
    }
    return tables, ab["pooled"], cd["pooled"]


def delta(stats):
    return (
        f"{stats['mean']:+.4f} ± {stats['se']:.4f} "
        f"({stats['gains']}/{stats['ties']}/{stats['losses']})"
    )


def show(tables):
    for stage, groups in (("training", "ab"), ("execution", "cd")):
        learning = stage == "training"
        for name in (*groups, "pooled"):
            table = tables[stage][name]
            print(stage, name, table["actual"])
            for task in records.TASKS:
                print(
                    task,
                    "reward / successes / change ± SE (wins/ties/losses) / validation steps",
                )
                for mode in (
                    fits.RULES if learning else ("direct", "once", "full", "chosen")
                ):
                    row = table[task][mode]
                    if learning:
                        d = row["vs_flat"]["reward"]
                        cost = row["cost"]["extra"]
                    else:
                        d = row["vs_direct"]
                        cost = row["val_env"]
                    print(
                        f"{mode:10} {row['reward']:+8.4f} {row['success']:6.2f}  {delta(d)}  {cost:.1f}"
                    )
                if learning:
                    for x, y in (
                        ("flat", "half"),
                        ("fixed", "hold"),
                        ("export", "pair"),
                    ):
                        print(x, "minus", y, delta(table[task][x]["vs_" + y]["reward"]))
                else:
                    print("full minus once", delta(table[task]["full"]["vs_once"]))
                    print("first disagreement", table[task]["decisions"])
            if learning:
                print("missed stops", table["braking"]["diagnostic"])
    print(
        "CartPole seed / steps (direct, once, full) / discounted advantage (backup, observed) / endings"
    )
    for trial in tables["cartpole"]:
        margin = (
            f"{trial['proposed']:+.6f} {trial['discounted_gain']:+.6f}"
            if trial["live"]
            else "no live disagreement"
        )
        print(
            trial["seed"],
            [round(x, 2) for x in trial["steps"]],
            margin,
            trial["endings"],
        )

    for row in tables["handoffs"]:
        print("critical handoffs", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--adverse", choices=("training", "execution"))
    out.add_argument(
        "--json",
        action="store_true",
        help="include all charges, controls and diagnostics",
    )
    args = parser.parse_args()
    result, ab, cd = summaries()
    if args.adverse == "training":
        fits.failures(ab, sys.stdout)
    elif args.adverse == "execution":
        steps.failures(cd, sys.stdout)
    elif args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        show(result)
