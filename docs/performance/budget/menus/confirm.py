"""Audit two panels of independent root checks and retain every disagreement."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from depth import EPS, TASKS, Decision, mean_se, side
from tail import TEST

DRAWS = (1, 2, 4, 8, 16)
PRIZE = 0.9 / (1.0 - 0.9)
DIRECT = ("prefix", "full", "greedy", "winner")
POLICIES = (
    "prefix",
    "full",
    "greedy",
    "agree",
    "verifier",
    *(f"draw{n}" for n in DRAWS),
)
ROOT = (
    "confirm_root,block,task,stream,offset,fit_seed,eval_seed,draw_seed,width,"
    "prefix_visits,prefix_rows,prefix_depth,visits,rows,depth,prefix,full,greedy,winner,"
    "prefix_regret,full_regret,greedy_regret,winner_regret,prefix_verifier,full_verifier,"
    "greedy_verifier,winner_verifier,prefix_draws,full_draws,sim_steps,bernoulli"
)
PAIR = "confirm_pair,block,task,stream,offset,n,prefix_mean,full_mean,winner"
INDEX = [
    "block",
    "task",
    "stream",
    "offset",
    *DIRECT,
    "full_minus_prefix",
    "winner_minus_full",
]


def records(path):
    with path.open(encoding="utf-8") as log:
        header = False
        for line in log:
            if line.rstrip().endswith(ROOT):
                assert not header and next(log).rstrip() == PAIR
                header = True
            elif line.startswith("confirm_"):
                assert header
                yield line.rstrip().split(",")
            elif line.startswith("test result:"):
                assert line.startswith("test result: ok.")
        assert header


def successes(n, value, previous):
    # Check the cumulative Bernoulli path independently of the rounded
    # incremental means. Each prefix doubles after the first observation.
    assert 0 <= value <= PRIZE
    k = round(value * n / PRIZE)
    assert 0 <= k - previous <= n - n // 2
    assert abs(value - k * PRIZE / n) <= 32 * math.ulp(PRIZE)
    return k


def draws(rows, key, prefix, full):
    first = last = 0
    for n in DRAWS:
        if prefix == full:
            yield f"draw{n}", prefix, False, False, False
            continue
        tag, b, task, s, i, size, x, y, winner = next(rows)
        assert (tag, int(b), task, int(s), int(i), int(size)) == (
            "confirm_pair",
            *key,
            n,
        )
        left, right = float(x), float(y)
        assert math.isfinite(left) and math.isfinite(right)
        assert int(winner) == (full if right > left else prefix)
        split = False
        if task == "Contracts":
            first = successes(n, left, first)
            last = successes(n, right, last)
            split = first == last and left != right
        yield f"draw{n}", int(winner), left == right, split, split and right > left


def root(rows, key, cases, totals):
    block, task, stream, offset = key
    tag, b, t, s, i, fit, seed, draw, w, *fields = next(rows)
    assert (tag, int(b), t, int(s), int(i)) == ("confirm_root", *key)
    base = (
        0x636F_6E66_0000_0000
        + block * 10_000_000
        + TASKS.index(task) * 1_000_000
        + stream * 4096
    )
    expected = base + 1024 + offset
    assert (int(fit), int(seed), int(draw)) == (base, expected, expected | (1 << 63))
    width = int(w)
    slots = 8 if task == "Contracts" else 4
    assert 1 <= width <= slots
    p, f, g, winner = actions = list(map(int, fields[6:10]))
    assert len(set(actions)) <= width
    labels = {}
    for a, r, y in zip(actions, fields[10:14], fields[14:18], strict=True):
        label = float(r), float(y)
        assert 0 <= a < slots and label[0] >= 0 and all(map(math.isfinite, label))
        assert labels.setdefault(a, label) == label
    prefix = Decision(*map(int, fields[:3]), p, labels[p][0])
    full = Decision(*map(int, fields[3:6]), f, labels[f][0])
    for d, visits in ((prefix, 8), (full, 128)):
        assert d.visits == visits * (width > 1)
        assert 0 <= d.depth <= d.rows <= d.visits and (d.depth > 0) == (width > 1)
    assert (
        0
        <= full.depth - prefix.depth
        <= full.rows - prefix.rows
        <= full.visits - prefix.visits
    )
    n = DRAWS[-1] * (p != f)
    extra = 2 * n if task == "Contracts" else 0
    assert tuple(map(int, fields[18:])) == (n, n, 2 * n + extra, extra)

    choices = {
        "prefix": p,
        "full": f,
        "greedy": g,
        "agree": f if g == f else p,
        "verifier": f if labels[f][1] > labels[p][1] else p,
    }
    delta = full.regret - prefix.regret
    for name, action, tie, split, switched in draws(rows, key, p, f):
        choices[name] = action
        totals[name, "ties"] += tie
        totals[name, "split"] += split
        totals[name, "rounded_switches"] += switched
        totals[name, "rounding"] += delta if switched else 0.0
    assert winner == choices["draw16"]
    if len(labels) > 1:
        cases.append([*key, *actions, delta, labels[winner][0] - full.regret])
    totals["initial"] += width > 1
    totals["disagree"] += p != f
    for side_name, d in (("prefix", prefix), ("full", full)):
        totals[side_name, "visits"] += d.visits
        totals[side_name, "rows"] += d.rows
        totals[side_name, "on_change"] += d.rows if p != f else 0
    return choices, {name: labels[a][0] for name, a in choices.items()}


def metrics(block, task, rows, cases):
    fits = defaultdict(list)
    worst = {}
    for stream in range(32):
        totals = Counter()
        for offset in range(TEST):
            key = block, task, stream, offset
            choices, regrets = root(rows, key, cases, totals)
            for name, regret in regrets.items():
                totals[name, "regret"] += regret
                totals[name, "primary"] += regret - regrets["draw16"]
                for base in ("prefix", "full"):
                    key = name, base
                    delta = regret - regrets[base]
                    totals[key] += delta
                    totals[key, "changed"] += choices[name] != choices[base]
                    totals[key, side(delta)] += 1
                    if delta > EPS and (key not in worst or delta > worst[key][0]):
                        worst[key] = delta, f"{stream}/{offset}"
        # Match the number of switches within the fit. A random subset has
        # the same marginal probability for every disagreeing root.
        for name in POLICIES:
            if name == "greedy":
                continue
            k = totals[(name, "prefix"), "changed"]
            assert k <= totals["disagree"]
            probability = k / totals["disagree"] if totals["disagree"] else 0.0
            totals[name, "random"] = (
                totals[name, "prefix"] - probability * totals["full", "prefix"]
            )
        for key, value in totals.items():
            fits[key].append(value)

    def per_root(key):
        return fmean(fits[key]) / TEST

    def paired(key):
        return mean_se([v / TEST for v in fits[key]])

    disagreements = sum(fits["disagree"])
    probes = per_root("disagree")
    for policy in POLICIES:
        tree = "prefix" if policy == "prefix" else "full"
        sampled = policy.startswith("draw")
        calls = 2 * int(policy[4:]) * probes if sampled else 0.0
        extra = calls if task == "Contracts" else 0.0
        out = {
            "block": block,
            "task": task,
            "rule": policy,
            "regret": per_root((policy, "regret")),
            "disagreements": disagreements,
            "initial": per_root("initial"),
            "visits": per_root((tree, "visits")),
            "rows": per_root((tree, "rows")),
            "rows_on_change": sum(fits[tree, "on_change"]) / disagreements
            if disagreements
            else "",
            "draws": calls,
            "sim_steps": calls + extra,
            "bernoulli": extra,
            "verifier_reads": 2 * probes if policy == "verifier" else 0.0,
        }
        for base in ("prefix", "full"):
            key = policy, base
            out[base + "_delta"], out[base + "_se"] = paired(key)
            for event in ("changed", "win", "loss"):
                out[f"{base}_{event}"] = sum(fits[key, event])
            out[base + "_worst"], out[base + "_case"] = worst.get(key, (0.0, ""))
        out["random_delta"], out["random_se"] = (
            paired((policy, "random")) if policy != "greedy" else ("", "")
        )
        out["primary_delta"], out["primary_se"] = paired((policy, "primary"))
        for k in ("ties", "split", "rounded_switches"):
            out[k] = sum(fits[policy, k]) if sampled else ""
        # The difference between two paired estimates needs its own
        # within-fit covariance. Recompute it before aggregating streams.
        rounding = count_full = ("", "")
        if sampled and task == "Contracts":
            rounding = paired((policy, "rounding"))
            count_full = mean_se(
                [
                    (delta - effect) / TEST
                    for delta, effect in zip(
                        fits[policy, "full"], fits[policy, "rounding"], strict=True
                    )
                ]
            )
        out["rounding_delta"], out["rounding_se"] = rounding
        out["count_full_delta"], out["count_full_se"] = count_full
        yield out


def check_csv(name, table, write):
    path = Path(__file__).with_name(f"confirm-{name}.csv")
    if write:
        with path.open("w", encoding="utf-8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(table)
    with path.open(encoding="utf-8") as data:
        for expected, stored in zip(table, csv.reader(data), strict=True):
            assert list(map(str, expected)) == stored, (expected, stored)
    print(name, len(table) - 1)


def analyze(path):
    rows = records(path)
    cases = [INDEX]
    summary = []
    for block in range(2):
        for task in TASKS:
            before = len(cases)
            for result in metrics(block, task, rows, cases):
                if not summary:
                    summary.append(list(result))
                assert list(result) == summary[0]
                summary.append(
                    [
                        f"{v:.10g}" if isinstance(v, float) else v
                        for v in result.values()
                    ]
                )
            print(block, task, "indexed", len(cases) - before)
    assert next(rows, None) is None
    return cases, summary


def compare_updates(log, incremental, cases, previous):
    # Both logs have already passed the panel checks. Match all root fields
    # except the chosen action and its two labels, then audit each checkpoint.
    fixed = [i for i, k in enumerate(ROOT.split(",")) if not k.startswith("winner")]
    changed = ((a, b) for a, b in zip(cases, previous, strict=True) if a != b)
    rounding = [
        [
            *INDEX[:4],
            "incremental_winner",
            "incremental_winner_minus_full",
            "successes",
            "incremental_prefix_mean",
            "incremental_full_mean",
            "exact_mean",
            "exact_minus_incremental",
        ]
    ]
    counts = Counter()
    worst = 0
    for a, b in zip(records(log), records(incremental), strict=True):
        if a[0] == "confirm_root":
            assert all(a[i] == b[i] for i in fixed), a[:5]
            prefix, full = a[15:17]
            continue
        assert a[:6] == b[:6]
        task, n = a[2], int(a[5])
        for x, y in zip(map(float, a[6:8]), map(float, b[6:8]), strict=True):
            drift = abs(x - y) / max(math.ulp(x), math.ulp(y))
            assert drift <= min(n - 1, 4), (a, b)
            worst = max(worst, drift)
            if task == "Contracts":
                # Recover the historical success count. These checkpoints
                # divide by powers of two, so the scaling is exact.
                assert x == round(y * n / PRIZE) * PRIZE / n, (a, b)
        if a[-1] == b[-1]:
            continue
        counts[task, n] += 1
        assert a[6] == a[7] and a[-1] == prefix and b[-1] == full
        if n == DRAWS[-1]:
            current, old = next(changed)
            assert task == "Contracts" and list(map(str, current[:4])) == a[1:5]
            # Replacing just these two fields must reproduce the old index.
            assert [*current[:7], old[7], current[8], old[9]] == old
            rounding.append(
                [
                    *old[:4],
                    old[7],
                    old[9],
                    round(float(a[6]) * n / PRIZE),
                    b[6],
                    b[7],
                    a[6],
                    current[9] - old[9],
                ]
            )
    assert next(changed, None) is None
    # Guard the frozen archive even when --write-index gets two current logs.
    assert counts == {
        ("Lake", 4): 1,
        ("Lake", 8): 2,
        ("Contracts", 4): 35,
        ("Contracts", 8): 49,
        ("Contracts", 16): 42,
    }, counts
    print("changed winners", dict(counts), "max mean drift in ULP", worst)
    return rounding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--incremental", type=Path, help="replay with historical means")
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    if args.write_index and not args.incremental:
        parser.error("regeneration requires both logs, supply --incremental")
    cases, summary = analyze(args.log)
    if args.incremental:
        previous, history = analyze(args.incremental)
        rounding = compare_updates(args.log, args.incremental, cases, previous)
        check_csv("incremental", history, args.write_index)
        check_csv("rounding", rounding, args.write_index)
    check_csv("cases", cases, args.write_index)
    check_csv("summary", summary, args.write_index)


if __name__ == "__main__":
    main()
