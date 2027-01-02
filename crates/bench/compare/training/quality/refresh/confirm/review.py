"""Check held-out policies by walking the graph until termination or a cycle."""

import json
import lzma
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from training.quality.cliff import cliff_step
from training.quality.refresh.collect import cases
from training.quality.refresh.review import STEPS, require

ARCHIVE = HERE / "policies.jsonl.xz"


def play(policy):
    require(re.fullmatch("[0-3]{37}", policy), "wrong physical action map")
    # A deterministic path either reaches the goal within 37 moves or repeats.
    goals = {47: True}
    for start in range(37):
        path = set()
        state = start
        while state not in goals and state not in path:
            path.add(state)
            state, _ = cliff_step(state, int(policy[state]))
        success = goals.get(state, False)
        for state in path:
            goals[state] = success
    return [goals[s] for s in range(37)]


def contrast(row):
    require(len(row["observed"]) == len(STEPS), "wrong regular trace length")
    require(len(row["omitted"]) == len(STEPS) - 2, "wrong omitted trace length")
    main = list(map(play, row["observed"]))
    changes = []
    for regular, skipped in zip(main[2:], row["omitted"], strict=True):
        changes.append([a - b for a, b in zip(regular, play(skipped), strict=True)])
    return changes


def results(archive=ARCHIVE):
    groups = defaultdict(list)
    seen = set()
    with lzma.open(archive, "rt", encoding="ascii") as stream:
        for line, (spec, model) in zip(stream, cases(confirm=True), strict=True):
            row = json.loads(line)
            require(
                row["spec"] == spec and row["model_seed"] == model,
                "changed training pair",
            )
            digest = row["sha256"]
            require(
                re.fullmatch("[0-9a-f]{64}", digest) and digest not in seen,
                "trace digest",
            )
            seen.add(digest)
            groups[spec["method"]].append(contrast(row))
    return groups


def sign(wins, losses):
    count = wins + losses
    return sum(math.comb(count, k) for k in range(wins, count + 1)) / 2**count


def effects(trials, span, states):
    size = len(span) * len(states)
    return [sum(trial[i][s] for i in span for s in states) / size for trial in trials]


def render(groups):
    fields = [
        "method",
        "intervals",
        "starts",
        "delta",
        "se",
        "positive",
        "tie",
        "negative",
        "p",
    ]
    lines = ["\t".join(fields)]
    cuts = [("all", range(146)), ("early", range(73)), ("late", range(73, 146))]
    starts = [("reset", [36]), ("others", range(36))]
    starts.extend((f"row{i}", range(12 * i, 12 * i + 12)) for i in range(3))
    for method, trials in groups.items():
        for name, span in cuts:
            for label, states in starts:
                values = effects(trials, span, states)
                up = sum(v > 0 for v in values)
                down = sum(v < 0 for v in values)
                mean = statistics.fmean(values)
                se = statistics.stdev(values) / math.sqrt(len(values))
                p = "-"
                if (
                    method == "double"
                    and name == "all"
                    and label in {"reset", "others"}
                ):
                    tail = sign(up, down) if label == "reset" else sign(down, up)
                    p = f"{tail:.6g}"
                lines.append(
                    f"{method}\t{name}\t{label}\t{mean:+.6f}\t{se:.6f}\t{up}\t{values.count(0)}\t{down}\t{p}"
                )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(results()), end="")
