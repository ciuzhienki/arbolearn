"""Check replay_budget --cadence output. Report paired seed contrasts."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from itertools import product
from statistics import fmean, stdev

# Each comparison uses the same training seeds within a task and stream.
# The third tests alternative schedules under a common cap, with unequal work.
PAIRS = (("Paced", "Held"), ("Budget", "Deferred"), ("Paced", "Budget"))
PLAN = ("warmup", "every", "per_trigger", "batch", "updates", "draws")
LIMITS = ("rows", "allowance", "capacity", "max_batch")
SCORES = ("final_return", "half_return", "reward_sum")
SCHEDULES = frozenset(name for pair in PAIRS for name in pair)
# Independent manifest of the complete validation experiment. Do not let
# a truncated run silently drop the last seeds, an entire task or a panel.
PANELS = {"aligned": 61_000, "partial": 62_000, "sparse": 63_000, "dense": 64_000}
TASKS = ("dry", "ice", "slippery", "inventory")
STREAMS = ("Coverage", "Online")


def check(row):
    rows, allowance, capacity, limit = (int(row[k]) for k in LIMITS)
    warmup, every, steps, batch, updates, draws = (int(row[k]) for k in PLAN)
    if not (
        0 < warmup <= min(capacity, rows)
        and 0 < batch <= limit
        and every > 0
        and steps > 0
    ):
        raise ValueError("invalid schedule")
    if updates != (1 + (rows - warmup) // every) * steps or draws != updates * batch:
        raise ValueError("inconsistent update count")
    if draws > allowance or allowance != draws + int(row["unused"]):
        raise ValueError("draw allowance mismatch")
    # Check the first and last releases. Between releases a linear budget
    # grows at a constant rate, so no interior release can exceed both.
    last = warmup + (updates // steps - 1) * every
    if steps * batch * rows > warmup * allowance or draws * rows > last * allowance:
        raise ValueError("over budget before the end")
    if not all(math.isfinite(float(row[k])) for k in SCORES):
        raise ValueError("nonfinite replay result")


def group(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    plans = {}
    limits = {}
    for row in rows:
        check(row)
        panel, name = row["panel"], row["schedule"]
        key = panel, row["task"], row["collection"]
        entry = groups[key][int(row["seed"])]
        if name in entry:
            raise ValueError(f"duplicate {key} {row['seed']} {name}")
        entry[name] = row
        resources = tuple(int(row[k]) for k in LIMITS)
        if resources != limits.setdefault(panel, resources):
            raise ValueError(f"resource limits differ in {panel}")
        plan = tuple(int(row[k]) for k in PLAN)
        if plan != plans.setdefault((panel, name), plan):
            raise ValueError(f"schedule changed across cases for {panel} {name}")
    if groups.keys() != set(product(PANELS, TASKS, STREAMS)):
        raise ValueError("missing or unknown panel, task or collection stream")
    for key, records in groups.items():
        panel, _, stream = key
        start = PANELS[panel]
        if records.keys() != set(range(start, start + 64)):
            raise ValueError(f"incomplete seed range for {key}")
        for seed, record in records.items():
            if record.keys() != SCHEDULES:
                raise ValueError(f"incomplete schedule comparison for {key} {seed}")
            if stream == "Coverage":
                scores = {
                    (float(r["reward_sum"]), int(r["positive"]))
                    for r in record.values()
                }
                if len(scores) != 1:
                    raise ValueError(f"coverage stream changed for {key} {seed}")
    for panel in PANELS:
        for first, second in PAIRS[:2]:
            if plans[panel, first] != plans[panel, second]:
                raise ValueError(f"schedules release different work in {panel}")
    return groups


def contrast(key, seeds, first, second):
    ordered = sorted(seeds)
    records = [seeds[s] for s in ordered]
    a, b = records[0][first], records[0][second]
    result = dict(zip(("panel", "task", "collection"), key, strict=True))
    result.update(
        first=first,
        second=second,
        seeds=len(seeds),
        start=ordered[0],
        first_draws=a["draws"],
        second_draws=b["draws"],
    )
    for score in SCORES:
        left = [float(r[first][score]) for r in records]
        right = [float(r[second][score]) for r in records]
        diff = [x - y for x, y in zip(left, right, strict=True)]
        for field, value in (
            ("first", fmean(left)),
            ("second", fmean(right)),
            ("delta", fmean(diff)),
            ("se", stdev(diff) / math.sqrt(len(diff))),
        ):
            result[f"{score}_{field}"] = format(value, ".12g")
        if score == "final_return":
            # Do not classify last-bit differences in expected return.
            losses = [s for s, x in zip(ordered, diff, strict=True) if x < -1e-10]
            result.update(
                wins=sum(x > 1e-10 for x in diff),
                losses=len(losses),
                worst_seed=ordered[diff.index(min(diff))] if losses else "",
                worst_delta=format(min(diff), ".12g"),
                loss_seeds=" ".join(map(str, losses)),
            )
    return result


EFFECTS = ("change", "drain", "stream", "interaction")
OUTCOMES = ("base_on_base", "cand_on_base", "base_on_cand", "cand_on_cand")
ACTION = ("state", "before", "after", "visits", "contribution", "revert_gain")


def check_effect(row, reference):
    """Validate the four cells against the two original on-policy fits."""
    a, b = row["baseline"], row["candidate"]
    aa, ba, ab, bb = (float(row[k]) for k in OUTCOMES)
    errors = [float(row[k]) for k in (*EFFECTS, "residual")]
    if not all(map(math.isfinite, (aa, ba, ab, bb, *errors))):
        raise ValueError("nonfinite crossover")
    if aa != float(reference[a]["final_return"]) or bb != float(
        reference[b]["final_return"]
    ):
        raise ValueError("crossover changed diagonal")
    if row["collection"] == "Coverage" and (aa != ab or ba != bb):
        raise ValueError("fixed stream depends on collector")
    expected = (
        bb - aa,
        ((ba - aa) + (bb - ab)) / 2,
        ((ab - aa) + (bb - ba)) / 2,
        (bb - ab) - (ba - aa),
    )
    if not all(
        math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-10)
        for x, y in zip(expected, errors[:4], strict=True)
    ):
        raise ValueError("incorrect crossover effects")
    if not 0 <= errors[-1] <= 1e-9 * max(1, abs(aa) + abs(bb)):
        raise ValueError("unexplained return difference")
    if any(row[k] for k in ACTION) or bb - aa < -1e-10:
        if not all(row[k] for k in ACTION):
            raise ValueError("missing state contribution")
        state, old, new = (int(row[k]) for k in ACTION[:3])
        visits, contribution, gain = (float(row[k]) for k in ACTION[3:])
        if (
            state < 0
            or old == new
            or visits <= 0
            or contribution >= 0
            or not all(map(math.isfinite, (visits, contribution, gain)))
        ):
            raise ValueError("invalid state contribution")
        for name, action in ((a, old), (b, new)):
            policy = reference[name]["final_policy"]
            if state >= len(policy) or policy[state] != str(action):
                raise ValueError("inconsistent state action")


def crossed(groups, source):
    by_key = {(key, b, a): {} for key in groups for a, b in PAIRS[:2]}
    for r in csv.DictReader(source):
        key = r["panel"], r["task"], r["collection"]
        seed = int(r["seed"])
        block = by_key.get((key, r["baseline"], r["candidate"]))
        if block is None or seed not in groups[key] or seed in block:
            raise ValueError("unknown or duplicate crossover")
        check_effect(r, groups[key][seed])
        block[seed] = r
    results = []
    for (key, a, b), block in sorted(by_key.items()):
        if block.keys() != groups[key].keys():
            raise ValueError("incomplete crossover")
        rows = [block[s] for s in sorted(block)]
        losses = [r for r in rows if float(r["change"]) < -1e-10]
        worst = min(losses, key=lambda r: float(r["change"]), default=None)
        result = dict(zip(("panel", "task", "collection"), key, strict=True))
        result.update(baseline=a, candidate=b, seeds=len(rows), losses=len(losses))
        for k in EFFECTS:
            v = [float(r[k]) for r in rows]
            result[k] = format(fmean(v), ".12g")
            result[k + "_se"] = format(stdev(v) / math.sqrt(len(v)), ".12g")
        result.update(
            max_residual=format(max(float(r["residual"]) for r in rows), ".6g"),
            improved=sum(float(r["revert_gain"]) > 1e-10 for r in losses),
            restored=sum(
                float(r["revert_gain"]) + float(r["change"]) >= -1e-10 for r in losses
            ),
        )
        for k in ("seed", *OUTCOMES, *ACTION):
            result["worst_" + k] = "" if worst is None else worst[k]
        results.append(result)
    return results


def report(source, destination, crossover=None):
    groups = group(csv.DictReader(source))
    rows = (
        crossed(groups, crossover)
        if crossover is not None
        else [
            contrast(key, g, a, b)
            for key, g in sorted(groups.items())
            for a, b in PAIRS
        ]
    )
    writer = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--crossover", help="summarize this --crossover run against --cadence on stdin"
    )
    args = cli.parse_args()
    if args.crossover:
        with open(args.crossover, encoding="utf-8", newline="") as data:
            report(sys.stdin, sys.stdout, data)
    else:
        report(sys.stdin, sys.stdout)
