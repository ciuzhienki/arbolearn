"""Check split searches and replay both root decisions from physical action evidence."""

import math
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent))
from effort import accounting
from evidence import (
    STARTS,
    TASKS,
    TEST,
    count,
    estimate,
    number,
    panel,
    require,
    rewards,
    run,
    score,
    table,
)

PANELS = {"development": 42_000_000, "replication": 43_000_000}
ARMS = ("Single", "Repeat", "Fresh", "Reverse")
READOUTS = ("Visits", "Value")
CAPS = (None, 32)
KEYS = tuple(product(CAPS, READOUTS, ARMS))
STAGES = {"full": "128", "even": "120", "matched": "Matched"}


def deployment(task, rows):
    arms = {}
    for row in rows:
        key = row["cap"], row["readout"], row["arm"]
        cap, _, arm = key
        require(key in KEYS and key not in arms, key)
        if cap is not None:
            count(cap, 32, 32)
        n = score(task, row["score"])
        trees = 1 if arm == "Single" else 2
        audit = row["audit"]
        ceiling = None if cap is None else cap // trees
        accounting(task, audit, trees * n, 128 // trees, ceiling)
        count(row["replaced"], 0, n)
        count(row["disagree"], 0, min(n, audit["asymmetric"]))
        if arm == "Repeat":
            for field in ("visits", "limited", "asymmetric", "ties"):
                require(audit[field] % 2 == 0, ("repeated", field))
            require(audit["work"]["transitions"] % 2 == 0, "repeated cost")
        arms[key] = row
    require(arms.keys() == set(KEYS), "missing policies")
    for cap, arm in product(CAPS, ARMS):
        a, b = (arms[cap, rule, arm] for rule in READOUTS)
        if not a["disagree"] or not b["disagree"]:
            for field in ("score", "audit", "replaced", "disagree"):
                require(a[field] == b[field], (arm, "unchanged readout", field))
    return arms


def check_trees(task, trees, total, full=None):
    width = TASKS[task]
    c = None
    if full is not None:
        c = min(full[0]["predictions"] // 2, *(x["predictions"] for x in full[1:]))
        if c < width:
            require(trees is None, "infeasible match")
            return
    require(
        trees is not None and len(trees) == 5, "one full search and four half searches"
    )
    for i, tree in enumerate(trees):
        budget = total if i == 0 else total // 2
        q, visits = tree["q"], tree["visits"]
        require(len(visits) == len(q) == width, "action coverage")
        count(tree["play"], 0, width - 1)
        for v, x in zip(visits, q, strict=True):
            count(v, 1, budget)
            number(x)
            require(1 <= x <= 16 if task == "Cart" else x <= 0, "Q")
        spent = tree["predictions"]
        count(spent, width, sum(visits))
        if full is None:
            count(sum(visits), budget, budget)
        else:
            cost = 2 * c if i == 0 else c
            count(spent, cost, cost)
            if cost == full[i]["predictions"]:
                require(tree == full[i], "nonbinding ceiling changed the evidence")
            else:
                count(sum(visits), cost, budget - 1)
    require(trees[1] == trees[2], "same-order repeat changed evidence")


def validate(task, block):
    count(block["diagnostic"], TEST, TEST)
    block["arms"] = deployment(task, block["arms"])
    require(len(block["fixed"]) == 128, "fixed roots")
    width = TASKS[task]
    for row in block["fixed"]:
        for rank in row["priority"]:
            count(rank, 0, width - 1)
        require(sorted(row["priority"]) == list(range(width)), "tie permutation")
        check_trees(task, row["full"], 128)
        check_trees(task, row["even"], 120)
        check_trees(task, row["matched"], 128, row["full"])
    require(len(block["noise"]) == 32, "noise roots")
    for group in block["noise"]:
        require(len(group) == 16, "independent permutations")
        for draw in group:
            require(len(draw) == 3, "three partners")
            for x in draw:
                number(x)


def read(raw=None):
    return {
        name: panel(
            STUDY,
            start,
            validate,
            Path(raw) / f"{name}.jsonl" if raw else None,
            name=name,
            xz=True,
        )
        for name, start in PANELS.items()
    }


def setting(task, cap):
    return f"{task} {cap or 'Full'}"


def costs(data):
    for task in TASKS:
        for cap, rule, arm in KEYS:
            panels = [
                [b["arms"][cap, rule, arm] for b in d[task]] for d in data.values()
            ]
            rows = [r for group in panels for r in group]
            audits = [r["audit"] for r in rows]
            steps = sum(sum(r["score"]["steps"]) for r in rows)
            visits = sum(a["visits"] for a in audits)
            initial = sum(a["work"]["roots"] for a in audits)
            predictions = sum(a["work"]["transitions"] for a in audits)
            yield [
                f"{setting(task, cap)} {rule} {arm}",
                *(f"{fmean(fmean(rewards(r)) for r in group):.2f}" for group in panels),
                steps,
                initial,
                visits,
                predictions,
                f"{predictions / steps:.2f}",
                sum(r["replaced"] for r in rows),
                sum(r["disagree"] for r in rows),
            ]


def contrasts():
    for rule in READOUTS:
        for plus, minus in (
            ("Fresh", "Single"),
            ("Reverse", "Fresh"),
            ("Repeat", "Single"),
        ):
            yield f"{rule} {plus} − {minus}", (rule, plus), (rule, minus)
    for arm in ARMS:
        yield f"{arm} Value − Visits", ("Value", arm), ("Visits", arm)


def changes(data):
    for task, cap in product(TASKS, CAPS):
        for name, plus, minus in contrasts():
            fields = [setting(task, cap), name]
            signal = True
            for d in data.values():
                diffs = []
                for block in d[task]:
                    x, y = (rewards(block["arms"][cap, *k]) for k in (plus, minus))
                    diffs.append([a - b for a, b in zip(x, y, strict=True)])
                means = [fmean(row) for row in diffs]
                signal &= fmean(means) > 2 * stdev(means) / math.sqrt(len(means))
                flat = [x for row in diffs for x in row]
                counts = (
                    sum(x > 0 for x in flat),
                    flat.count(0),
                    sum(x < 0 for x in flat),
                )
                fields.extend(
                    (estimate(means), "/".join(map(str, counts)), f"{min(flat):.2f}")
                )
            yield [*fields, "Yes" if signal else "No"]


def rank(visits, scores, priority):
    actions = range(len(priority))
    by_value = max(actions, key=lambda i: (scores[i], -priority[i]))
    by_visits = max(actions, key=lambda i: (visits[i], scores[i], -priority[i]))
    return by_visits, by_value


def choices(left, right, priority):
    """Round each mean once. Compare physical actions before applying tie ranks."""
    visits, q = left["visits"], left["q"]
    equal = q
    if right is not None:
        pairs = list(zip(visits, right["visits"], strict=True))
        values = [
            (Fraction(a), Fraction(b)) for a, b in zip(q, right["q"], strict=True)
        ]
        visits = [n + m for n, m in pairs]
        q = [
            float((a * n + b * m) / (n + m))
            for (a, b), (n, m) in zip(values, pairs, strict=True)
        ]
        equal = [float((a + b) / 2) for a, b in values]

    return visits, rank(visits, q, priority), rank(visits, equal, priority)


def survivor(visits):
    """Return the two equally visited finalists only if one action fell behind."""
    top = {i for i, v in enumerate(visits) if v == max(visits)}
    return top if len(visits) == 3 and len(top) == 2 else set()


def fixed(data):
    for task in TASKS:
        rows = [r for d in data.values() for b in d[task] for r in b["fixed"]]
        for stage, label in STAGES.items():
            counts = [Counter() for _ in ARMS]
            patterns = [Counter() for _ in ARMS]
            for row in rows:
                trees = row[stage]
                if trees is None:
                    continue
                single, first, repeat, fresh, reverse = trees
                runs = [
                    (single, None),
                    (first, repeat),
                    (first, fresh),
                    (first, reverse),
                ]
                baseline = choices(single, None, row["priority"])[1]
                for (left, right), tally, modes in zip(
                    runs, counts, patterns, strict=True
                ):
                    visits, (by_n, by_q), (alt_n, alt_q) = choices(
                        left, right, row["priority"]
                    )
                    if right is repeat:
                        control = choices(left, None, row["priority"])
                        require(control[1] == (by_n, by_q), "repeat changed choice")
                    modes[tuple(sorted(visits, reverse=True))] += 1
                    tally["n"] += 1
                    tally["predictions"] += left["predictions"] + (
                        right["predictions"] if right else 0
                    )
                    tally["visits"] += sum(visits)
                    tally["switch"] += by_n != by_q
                    tally["against_n"] += by_n != baseline[0]
                    tally["against_q"] += by_q != baseline[1]
                    tally["equal_n"] += alt_n != by_n
                    tally["equal_q"] += alt_q != by_q
                    if right:
                        shared = survivor(left["visits"]) & survivor(right["visits"])
                        if len(shared) == 1:
                            require(by_n in shared, "expected one common finalist")
                            tally["shared"] += 1
                            tally["conflicts"] += by_n != by_q
            for arm, tally, modes in zip(ARMS, counts, patterns, strict=True):
                mode = "—"
                if modes:
                    pattern, count_ = modes.most_common(1)[0]
                    mode = f"{'/'.join(map(str, pattern))} ({count_})"
                yield [
                    f"{task} {label} {arm}",
                    len(rows) - tally["n"],
                    mode,
                    tally["visits"],
                    tally["predictions"],
                    f"{tally['against_n']} / {tally['against_q']}",
                    tally["switch"],
                    f"{tally['equal_n']} / {tally['equal_q']}",
                    tally["shared"],
                    tally["conflicts"],
                ]


def crossed(data):
    """Post hoc comparison of Single and Repeat on the same three-action root."""
    for stage, budget in [("full", 128), ("even", 120)]:
        for name, panel_ in data.items():
            counts = {key: Counter() for key in ("Same", "Different")}
            for block in panel_["Pendulum"]:
                for item in block["fixed"]:
                    one, half, *_ = item[stage]
                    priority = item["priority"]

                    # Repeating every count preserves visit order and each Q.
                    def pick(visits, values, order=priority):
                        return rank(visits["visits"], values["q"], order)[0]

                    def eliminated(row):
                        visits = row["visits"]
                        require(visits.count(min(visits)) == 1, "no single elimination")
                        return visits.index(min(visits))

                    same = eliminated(one) == eliminated(half)
                    count_ = counts["Same" if same else "Different"]
                    count_["roots"] += 1
                    end = pick(half, half)
                    if pick(one, one) != end:
                        count_[pick(half, one) == end, pick(one, half) == end] += 1
            for key, c in counts.items():
                buckets = [c[n, q] for n, q in ((1, 0), (0, 1), (1, 1), (0, 0))]
                yield [name.title(), budget, key, c["roots"], sum(buckets), *buckets]


def correlation(groups):
    """Pool residuals only after subtracting each root's own three means."""
    sums = [[], [], []]
    constants = [0] * 3
    for group in groups:
        for i, values in enumerate(zip(*group, strict=True)):
            mean = fmean(values)
            constants[i] += min(values) == max(values)
            sums[i].extend(v - mean for v in values)
    df = len(sums[0]) - len(groups)

    def variance(values):
        return math.fsum(v * v for v in values) / df

    first = sums[0]
    var = variance(first)
    result = [len(groups), "/".join(map(str, constants)), f"{var:.6g}"]
    for partner in sums[1:]:
        pairs = list(zip(first, partner, strict=True))
        covariance = math.fsum(x * y for x, y in pairs) / df
        denominator = math.sqrt(var * variance(partner))
        corr = f"{covariance / denominator:+.4f}" if denominator else "—"
        # Direct summation preserves near-perfect cancellation for reversed pairs.
        avg = variance((x + y) / 2 for x, y in pairs)
        result.extend((corr, f"{avg:.6g}"))
    return result


def tables(data):
    yield table(
        [
            "Policy",
            "Development",
            "Replication",
            "Steps",
            "Initial",
            "Visits",
            "Predictions",
            "Predictions per Step",
            "Overrides",
            "Readout Changes",
        ],
        costs(data),
    )
    yield table(
        [
            "Task and Cap",
            "Contrast",
            "Development ± SE",
            "Better/Same/Worse",
            "Worst",
            "Replication ± SE",
            "Better/Same/Worse",
            "Worst",
            "Pass in Both Panels",
        ],
        changes(data),
    )
    yield table(
        [
            "Task and Search",
            "Skipped",
            "Visit Mode (Roots)",
            "Visits",
            "Predictions",
            "Change from Single (Visits / Value)",
            "Readout Changes",
            "Equal Weight Changes (Visits / Value)",
            "One Shared Finalist",
            "Value Rejects Finalist",
        ],
        fixed(data),
    )
    yield table(
        [
            "Panel",
            "Visits",
            "Eliminated Action",
            "Roots",
            "Switches",
            "Counts Alone",
            "Q Alone",
            "Either",
            "Both Required",
        ],
        crossed(data),
    )
    yield table(
        [
            "Panel and Task",
            "Roots",
            "Constant First/Fresh/Reverse",
            "First Variance",
            "Fresh Correlation",
            "Fresh Pair Variance",
            "Reverse Correlation",
            "Reverse Pair Variance",
        ],
        [
            [
                f"{name.title()} {task}",
                *correlation([g for b in blocks for g in b["noise"]]),
            ]
            for name, d in data.items()
            for task, blocks in d.items()
        ],
    )


def write_rows(data, out):
    fields = [f"{cap or 'Full'} {rule} {arm}" for cap, rule, arm in KEYS]
    out.writerow(["panel", "task", "seed", "start", *fields])
    for name, d in data.items():
        for task, blocks in d.items():
            for block in blocks:
                for i in range(STARTS):
                    returns = [rewards(block["arms"][k])[i] for k in KEYS]
                    out.writerow([name, task, block["seed"], i, *returns])


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
