"""Verify paired experiment blocks, model work and the integrated information controls."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANELS = (1873000, 1874000, 1875000, 1876000)
TASKS = (
    "cart-pole",
    "pendulum",
    "sparse-corridor",
    "dry-lake",
    "learned-dry-lake",
    "slippery",
    "learned-slippery",
    "cue-blind",
    "cue-memory",
    "cliff-primitive",
    "cliff-transfer",
    "take-away",
    "public-guesser",
    "private-reporter",
)
METRICS = (
    "cue_blind",
    "cue_memory",
    "public_joint",
    "public_bound",
    "public_first_opponent",
    "public_full_opponent",
    "public_honest",
    "public_honest_balanced",
    "private_joint",
    "private_bound",
    "public_actor_effect",
    "public_opponent_effect",
)


def require(ok, note):
    if not ok:
        raise ValueError(note)


def check(row, task, seed, visits):
    require(
        (row["task"], int(row["seed"]), int(row["simulations"]))
        == (task, seed, visits),
        "unpaired task",
    )
    require(
        all(math.isfinite(float(x)) for k, x in row.items() if k != "task" and x),
        "nonfinite observation",
    )
    steps, roots, calls = (
        int(row[k]) for k in ("environment_steps", "roots", "model_steps")
    )
    require(
        0 <= steps <= 64 and roots > 0 and 0 < calls <= roots * visits * 24, "budget"
    )
    if task in ("public-guesser", "private-reporter"):
        require((steps, roots, calls) == (0, 3, 3 * visits), "signal cost")
    if task in TASKS[2:7]:
        require(
            0 <= int(row["empty_roots"]) <= roots
            and 0 <= int(row["goals"]) <= roots * visits,
            "goal accounting",
        )
        for key in (
            "expected",
            "uniform_leaf",
            "greedy_leaf",
            "centered",
            "full_expansion",
        ):
            require(
                0 <= float(row[key]) <= float(row["optimal"]) + 1e-12,
                "integrated score",
            )
    if task.startswith("cliff-"):
        require(
            steps >= roots
            and (-int(row["score"]) - steps) % 99 == 0
            and float(row["score"]) <= -steps,
            "cliff return",
        )


def verify_beliefs(record, signal):
    require(
        record["cue_blind"] == (0.5, 0.5) and record["cue_memory"] == (0.5, 1.0),
        "cue history",
    )
    for role in ("public", "private"):
        require(record[role + "_joint"] == signal[role], "joint score")
        require(
            all(
                x <= bound + 1e-12
                for x, bound in zip(signal[role], record[role + "_bound"], strict=True)
            ),
            "information bound",
        )
    aa, bb = signal["public"]
    first, ba = record["public_first_opponent"]
    ab, full = record["public_full_opponent"]
    require(first == aa and full == bb, "wrong crossed policy")
    for metric, delta in (
        ("public_actor_effect", (ba - aa + bb - ab) / 2),
        ("public_opponent_effect", (ab - aa + bb - ba) / 2),
    ):
        baseline, value = record[metric]
        require(baseline == 0 and abs(value - delta) < 1e-12, "public decomposition")


def results():
    metrics = defaultdict(list)
    costs = defaultdict(list)
    for first in PANELS:
        signal = defaultdict(dict)
        with (HERE / f"panel-{first}.csv").open() as src:
            rows = csv.DictReader(src)
            for task in TASKS:
                for seed in range(first, first + 32):
                    pair = next(rows), next(rows)
                    for visits, row in zip((1, 32), pair, strict=True):
                        check(row, task, seed, visits)
                    scores = tuple(float(r["score"]) for r in pair)
                    metrics[task].append(scores)
                    costs[task].append(tuple(int(r["model_steps"]) for r in pair))
                    if task in TASKS[-2:]:
                        signal[seed][task.split("-")[0]] = scores
                    if task in TASKS[2:7]:
                        metrics[task + "_expected"].append(
                            tuple(float(r["expected"]) for r in pair)
                        )
            require(next(rows, None) is None, "extra task")
        with (HERE / f"beliefs-{first}.csv").open() as src:
            rows = csv.DictReader(src)
            for seed in range(first, first + 32):
                record = {}
                for key in METRICS:
                    row = next(rows)
                    require(
                        int(row["seed"]) == seed and row["metric"] == key,
                        "unpaired belief",
                    )
                    pair = float(row["first"]), float(row["full"])
                    require(all(map(math.isfinite, pair)), "nonfinite belief")
                    metrics[key].append(pair)
                    record[key] = pair
                verify_beliefs(record, signal[seed])
            require(next(rows, None) is None, "extra belief")
    return metrics, costs


def render():
    metrics, costs = results()
    lines = [
        "task\tfirst\tfull\tdelta\tse\twins\tties\tlosses\tfirst_calls\tfull_calls"
    ]
    for task in (*TASKS, *(t + "_expected" for t in TASKS[2:7]), *METRICS):
        a, b = map(statistics.fmean, zip(*metrics[task], strict=True))
        d = [y - x for x, y in metrics[task]]
        error = statistics.stdev(d) / math.sqrt(len(d))
        work = (
            "\t".join(map(str, map(sum, zip(*costs[task], strict=True))))
            if task in costs
            else "-\t-"
        )
        lines.append(
            f"{task}\t{a:.6f}\t{b:.6f}\t{statistics.fmean(d):+.6f}\t{error:.6f}\t{sum(x > 0 for x in d)}\t{d.count(0)}\t{sum(x < 0 for x in d)}\t{work}"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
