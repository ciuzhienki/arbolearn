"""Check every policy and rebuild the CliffWalking target-copy tables offline."""

import json
import lzma
import math
import statistics
import struct
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from training.quality.cliff import cliff_rollout, cliff_step
from training.quality.refresh.collect import cases

ARCHIVE = HERE / "runs.jsonl.xz"
STEPS = [*range(0, 1025, 7), 1024]
GAMMA = 0.95
LIVE = list(range(37))
EDGES = [[cliff_step(s, a) for a in range(4)] for s in LIVE]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def optimal(state):
    if state == 47:
        return 0.0
    y, x = divmod(state, 12)
    # From reset first climb to row 2. Above the cliff use a shortest safe path.
    distance = 13 if state == 36 else (2 - y) + (11 - x) + 1
    return -(1 - GAMMA**distance) / (1 - GAMMA)


TRUTH = [[r + GAMMA * optimal(d) for d, r in edges] for edges in EDGES]


def evaluate(actions):
    """Compose the deterministic policy eight times, doubling the horizon to 256."""
    dest, score = map(list, zip(*(EDGES[s][a] for s, a in enumerate(actions))))
    dest.extend([47] * 11)
    score.extend([0.0] * 11)
    discount = GAMMA
    for _ in range(8):
        score = [v + discount * score[d] for v, d in zip(score, dest, strict=True)]
        dest = [dest[d] for d in dest]
        discount *= discount
    return score[:37], [d == 47 for d in dest[:37]]


@dataclass
class Policy:
    step: int
    actions: list
    gaps: list
    goals: list
    rmse: float
    path: list


def restore(row, legal, step):
    require(row["step"] == step, "wrong observation time")
    raw = bytes.fromhex(row["q_f32_le"])
    require(len(raw) == 148 * 4, "incomplete action table")
    actions, gaps, errors = [], [], []
    for s, (qs, order) in enumerate(
        zip(struct.iter_unpack("<4f", raw), legal, strict=True)
    ):
        require(all(map(math.isfinite, qs)), "nonfinite action value")
        best, second, *_ = sorted(qs, reverse=True)
        actions.append(order[qs.index(best)])
        gaps.append(best - second)
        errors.extend((q - TRUTH[s][a]) ** 2 for q, a in zip(qs, order, strict=True))
    scores, goals = evaluate(actions)
    goal, score, path = cliff_rollout(actions)
    require(goal == goals[36] and abs(score - scores[36]) < 1e-9, "reset rollout")
    rmse = math.sqrt(statistics.fmean(errors))
    for key, expected in (
        ("q_rmse", rmse),
        ("start", score),
        ("mean", statistics.fmean(scores)),
    ):
        require(abs(row["quality"][key] - expected) < 1e-9, f"bad {key} at {step}")
    return Policy(step, actions, gaps, goals, rmse, path)


def read_run(run, case):
    spec, model = case
    require(run["spec"] == spec and run["model_seed"] == model, "wrong training case")
    require(run["live"] == LIVE and run["legal"][37:] == [[]] * 11, "wrong states")
    legal = run["legal"][:37]
    require(all(sorted(a) == list(range(4)) for a in legal), "invalid legal order")
    losses = run["losses"]
    require(
        len(losses) == 1024 and all(math.isfinite(x) and x >= 0 for x in losses),
        "losses",
    )
    for key, times in [("observed", STEPS), ("omitted", STEPS[2:])]:
        rows = run[key]
        require(len(rows) == len(times), "missing or surplus observations")
        yield [restore(r, legal, t) for r, t in zip(rows, times, strict=True)]


def divergence(left, right):
    for s in left.path:
        if s == 47:
            break
        if left.actions[s] != right.actions[s]:
            return s
    raise ValueError("success changed with identical reset actions")


def summarize(main, forks):
    counts = Counter()
    flips = []
    for left, right in pairwise(main):
        delta = right.goals[36] - left.goals[36]
        if delta:
            s = divergence(left, right)
            counts["gains" if delta > 0 else "losses"] += 1
            counts["improved_error_on_loss"] += int(
                delta < 0 and right.rmse < left.rmse
            )
            flips.append((right.step, delta, s, left.gaps[s], right.gaps[s]))
    for regular, skipped in zip(main[2:], forks, strict=True):
        require(regular.step == skipped.step, "mismatched intervention endpoints")
        delta = regular.goals[36] - skipped.goals[36]
        counts["wins"] += int(delta > 0)
        counts["defeats"] += int(delta < 0)
        counts["other"] += sum(regular.goals[:36]) - sum(skipped.goals[:36])
        counts["changed"] += int(regular.actions != skipped.actions)
    counts["reset"] = (counts["wins"] - counts["defeats"]) / len(forks)
    counts["other"] /= 36 * len(forks)
    counts["final_reset"] = int(main[-1].goals[36])
    counts["final_other"] = sum(main[-1].goals[:36])
    counts["final_rmse"] = main[-1].rmse
    counts["tail"] = int(main[-1].goals[36] != main[-2].goals[36])
    return counts, flips


def results(archive=ARCHIVE):
    groups = defaultdict(list)
    initial = None
    with lzma.open(archive, "rt", encoding="ascii") as stream:
        for line, case in zip(stream, cases(), strict=True):
            run = json.loads(line)
            main, forks = read_run(run, case)
            spec, _ = case
            start = run["legal"], run["observed"][0]["q_f32_le"]
            if spec["method"] == "dqn":
                initial = start
            else:
                require(start == initial, "estimators started differently")
            panel = "original" if spec["seed"] < 10000 else "fresh"
            counts, flips = summarize(main, forks)
            groups[panel, spec["method"]].append((spec["seed"], counts, flips))
    return groups


def choose(legal, values):
    return [actions[q.index(max(q))] for actions, q in zip(legal, values, strict=True)]


def historical():
    """Compare the original seed panel with the already published A16 results."""
    with lzma.open(HERE.parent / "runs.jsonl.xz", "rt") as f:
        next(f)
        old = {
            (r["spec"]["seed"], r["spec"]["method"]): r
            for r in map(json.loads, f)
            if r["spec"]["task"] == "cliff"
        }
    require(len(old) == 12, "incomplete A16 panel")
    with lzma.open(ARCHIVE, "rt") as f:
        for line in f:
            run = json.loads(line)
            spec = run["spec"]
            key = spec["seed"], spec["method"]
            if spec["seed"] >= 10000:
                continue
            reference = old.pop(key)
            for name in ("batch", "gamma", "hidden", "rate", "steps", "sync"):
                require(
                    spec[name] == reference["spec"][name], "different training settings"
                )
            legal = run["legal"][:37]
            require(legal == reference["fixture"]["legal"], "different action order")
            peer = reference["rust"]
            losses = zip(run["losses"], peer["losses"], strict=True)
            first = next(
                (
                    i
                    for i, (a, b) in enumerate(losses, 1)
                    if struct.pack("<f", a) != struct.pack("<f", b)
                ),
                "-",
            )
            cpu = struct.iter_unpack(
                "<4f", bytes.fromhex(run["observed"][-1]["q_f32_le"])
            )

            a, b = choose(legal, cpu), choose(legal, peer["values"])
            yield [
                *key,
                first,
                sum(i != j for i, j in zip(a, b, strict=True)),
                int(evaluate(a)[1][36]),
                int(evaluate(b)[1][36]),
            ]
    require(not old, "missing cross-backend pairs")


def tables(groups):
    yield [
        "panel",
        "method",
        "n",
        "final_reset",
        "final_other",
        "final_rmse",
        "gains",
        "losses",
        "lower_rmse",
        "flips_tied",
        "median_before",
        "median_after",
        "tail",
    ]
    for key, rows in groups.items():
        totals = sum((r for _, r, _ in rows), Counter())
        gaps = [(x, y) for _, _, flips in rows for _, _, _, x, y in flips]
        yield [
            *key,
            len(rows),
            totals["final_reset"],
            totals["final_other"],
            f"{totals['final_rmse'] / len(rows):.6f}",
            totals["gains"],
            totals["losses"],
            totals["improved_error_on_loss"],
            sum(min(pair) == 0 for pair in gaps),
            *(f"{statistics.median(g):.6f}" for g in zip(*gaps, strict=True)),
            totals["tail"],
        ]
    yield []
    yield [
        "panel",
        "method",
        "forks",
        "policy_changes",
        "wins",
        "defeats",
        "reset_delta",
        "reset_se",
        "other_delta",
        "other_se",
    ]
    for key, rows in groups.items():
        totals = sum((r for _, r, _ in rows), Counter())
        effects = []
        for name in ("reset", "other"):
            values = [r[name] for _, r, _ in rows]
            effects.extend(
                [
                    f"{statistics.fmean(values):+.6f}",
                    f"{statistics.stdev(values) / math.sqrt(len(values)):.6f}",
                ]
            )
        yield [
            *key,
            len(rows) * (len(STEPS) - 2),
            totals["changed"],
            totals["wins"],
            totals["defeats"],
            *effects,
        ]
    yield []
    yield [
        "seed",
        "method",
        "first_loss_bit",
        "different_actions",
        "cpu_goal",
        "a16_goal",
    ]
    yield from historical()


def render(groups):
    return "".join("\t".join(map(str, row)) + "\n" for row in tables(groups))


if __name__ == "__main__":
    print(render(results()), end="")
