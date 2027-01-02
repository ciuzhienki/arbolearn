"""Verify the discounted-tail experiment, its calibration split and every disagreement."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from depth import EPS, TASKS, Decision, mean_se, side
from gate import ARMS as GATE_ARMS
from gate import REASONS

ARMS = (*GATE_ARMS, "tail", "calibrated")
PAIRS = [(a, b) for i, a in enumerate(ARMS) for b in ARMS[:i]]
HEADERS = (
    (
        "tail_train,task,stream,offset,width,reason,margin,prefix_rows,freeze_rows,"
        "full_rows,freeze_action,full_action,freeze_value,full_value"
    ),
    "tail_fit,task,stream,eligible,radius",
    "tail_panel,task,stream,offset,width,reason,margin,arm,visits,rows,depth,action,regret,verifier",
)
INDEX = Path(__file__).with_name("tail-cases.csv")
TRAIN, TEST = 127, 128


def records(path):
    with path.open(encoding="utf-8") as log:
        header = False
        for line in log:
            # The Rust test runner can prepend the test name on the first line.
            if line.rstrip().endswith(HEADERS[0]):
                assert not header
                for expected in HEADERS[1:]:
                    assert next(log).rstrip() == expected
                header = True
            elif line.startswith("tail_"):
                assert header
                yield line.rstrip().split(",")
            elif line.startswith("test result:"):
                assert line.startswith("test result: ok.")
        assert header


def check_evidence(width, reason, margin, slots):
    assert 1 <= width <= slots and reason in REASONS
    assert (width == 1) == (reason == "forced")
    assert math.isfinite(margin) and margin >= 0
    assert margin == 0 or reason == "separate"


def radius(scores):
    # One-based ceil(0.9 * (n + 1)), evaluated with integers.
    rank = len(scores) + 1 - (len(scores) + 1) // 10
    return math.inf if rank > len(scores) else sorted(scores)[rank - 1]


def calibration(rows, task, stream, slots):
    costs = Counter()
    scores = []
    for offset in range(TRAIN):
        tag, t, s, i, w, reason, m, p, *rest = next(rows)
        assert (tag, t, int(s), int(i)) == ("tail_train", task, stream, offset)
        width, margin, prefix = int(w), float(m), int(p)
        check_evidence(width, reason, margin, slots)
        assert 0 <= prefix <= 8 and (prefix > 0) == (width > 1)
        costs["initial"] += width > 1
        if margin == 0:
            assert rest == ["-"] * 6
            costs["visits"] += 8 * (width > 1)
            costs["rows"] += prefix
            continue
        f, u, a, b, x, y = rest
        freeze, full = int(f), int(u)
        assert prefix <= min(freeze, full) <= max(freeze, full) <= prefix + 120
        assert 0 <= int(a) < slots and 0 <= int(b) < slots
        left, right = float(x), float(y)
        assert math.isfinite(left) and math.isfinite(right)
        assert int(a) != int(b) or left == right
        # A tie retains a verifier winner even when the actions differ.
        scores.append(math.nextafter(margin, math.inf) if right > left else 0.0)
        costs["visits"] += 2 * 128
        costs["rows"] += freeze + full
    tag, t, s, eligible, value = next(rows)
    assert (tag, t, int(s), int(eligible)) == ("tail_fit", task, stream, len(scores))
    bound = radius(scores)
    assert float(value) == bound, (task, stream, value, bound)
    costs["eligible"] = len(scores)
    costs["full preferred"] = sum(score > 0 for score in scores)
    costs["verifier reads"] = 2 * len(scores)
    return bound, costs


def panel(rows, key, slots, bound, cases):
    task, stream, offset = key
    decisions, labels = {}, {}
    evidence = set()
    for name in ARMS:
        tag, t, s, i, w, reason, m, arm, v, n, d, a, r, y = next(rows)
        assert (tag, t, int(s), int(i), arm) == ("tail_panel", *key, name)
        width, margin = int(w), float(m)
        check_evidence(width, reason, margin, slots)
        evidence.add((width, reason, margin))
        row = Decision(int(v), int(n), int(d), int(a), float(r))
        assert row.visits == (8 if arm == "prefix" else 128) * (width > 1)
        assert 0 <= row.depth <= row.rows <= row.visits
        assert (row.depth > 0) == (width > 1)
        assert 0 <= row.action < slots and math.isfinite(row.regret) and row.regret >= 0
        label = row.regret, float(y)
        assert math.isfinite(label[1]) and labels.setdefault(row.action, label) == label
        decisions[name] = row
    assert len(evidence) == 1
    width, reason, margin = evidence.pop()
    assert len(labels) <= width
    prefix, full, freeze = (decisions[name] for name in ARMS[:3])
    assert prefix.depth == freeze.depth <= full.depth
    for row in (full, freeze):
        assert 0 <= row.rows - prefix.rows <= row.visits - prefix.visits
    if width == 1:
        assert len(set(decisions.values())) == 1
    frozen = {
        "gate": reason == "separate",
        "tail": margin > 0,
        "calibrated": margin > bound,
    }
    for name, use_cap in frozen.items():
        assert decisions[name] == (freeze if use_cap else full), (*key, name)
    if len(labels) > 1:
        cases.append(
            [
                task,
                str(stream),
                str(offset),
                reason,
                *(str(decisions[name].action) for name in ARMS),
                str(full.regret - prefix.regret),
                str(freeze.regret - full.regret),
            ]
        )
    verifier = {name: labels[row.action][1] for name, row in decisions.items()}
    return decisions, frozen, verifier, margin


def compare(totals, arm):
    # Randomly freeze active roots in this fit with probability p. Singletons
    # have zero differences and therefore contribute zero to the expectation.
    saving = totals["full", "rows"] - totals[arm, "rows"]
    available = totals["full", "rows"] - totals["freeze", "rows"]
    if available > 0 and 0 <= saving <= available:
        p = saving / available
        totals[arm, "random"] = totals[arm, "full"] - p * totals["freeze", "full"]
    totals[arm, "saving"] = saving


def estimate(values):
    mean, error = mean_se(values)
    return f"{mean:+.9g} ± {error:.5g}"


def analyze(rows, task, cases):
    start = len(cases)
    slots = 8 if task == "Contracts" else 4
    training, fits = defaultdict(list), defaultdict(list)
    counts = Counter()
    worst = {}
    shifts = []
    for stream in range(32):
        bound, costs = calibration(rows, task, stream, slots)
        for item, cost in costs.items():
            training[item].append(cost)
        counts["radius zero"] += bound == 0
        counts["radius infinite"] += math.isinf(bound)
        totals = Counter()
        for offset in range(TEST):
            key = task, stream, offset
            arms, frozen, verifier, margin = panel(rows, key, slots, bound, cases)
            if len({a.action for a in arms.values()}) > 1:
                regrets = [a.regret for a in arms.values()]
                counts["tied cases"] += max(regrets) - min(regrets) <= EPS
            for name, d in arms.items():
                for field in ("regret", "visits", "rows", "depth"):
                    totals[name, field] += getattr(d, field)
            for a, b in PAIRS:
                delta = arms[a].regret - arms[b].regret
                totals[a, b] += delta
                counts[a, b, "changed"] += arms[a].action != arms[b].action
                counts[a, b, side(delta)] += 1
                if delta > EPS and ((a, b) not in worst or delta > worst[a, b][0]):
                    worst[a, b] = delta, stream, offset
            prefix = arms["prefix"]
            counts["forced"] += not prefix.visits
            counts["positive boundary"] += margin == bound > 0
            shift = arms["full"].regret - prefix.regret
            shifts.append((shift, stream, offset))
            change = side(shift)
            worse = verifier["full"] > verifier["freeze"]
            # Post hoc. A comparison of two identical actions cannot detect
            # a reversal that would require keeping the prefix as a third choice.
            if arms["full"].action == arms["freeze"].action != prefix.action:
                counts["shared", change] += 1
                if verifier["prefix"] > verifier["full"]:
                    counts["prefer prefix", change] += 1
            damage = min(shift, arms["freeze"].regret - prefix.regret)
            if damage > EPS:
                counts["both worse"] += 1
                counts["unavoidable"] += damage
            net = arms["calibrated"].regret - prefix.regret
            if net > EPS:
                counts["positive"] += net
            truth = side(arms["freeze"].regret - arms["full"].regret)
            for arm, active in {"freeze": bool(prefix.visits), **frozen}.items():
                counts[arm, "frozen"] += active
                counts[arm, "verifier error"] += active and worse
                counts[arm, "verified loss"] += active and worse and truth == "loss"
                outcome = side(arms[arm].regret - prefix.regret)
                counts[arm, change, outcome] += 1
        for arm in ARMS[3:]:
            compare(totals, arm)
        for stat, value in totals.items():
            fits[stat].append(value / TEST)

    print(task, "disagreements", len(cases) - start)
    shifts.sort(key=lambda x: abs(x[0]), reverse=True)
    print("largest full - prefix changes", shifts[:4])
    print(
        "sum for first three and rest",
        math.fsum(x[0] for x in shifts[:3]),
        math.fsum(x[0] for x in shifts[3:]),
    )
    for group in ("shared", "prefer prefix"):
        print(
            group, "win/tie/loss", *(counts[group, k] for k in ("win", "tie", "loss"))
        )
    print(
        "both worse, minimum and calibrated positive loss",
        counts["both worse"],
        counts["unavoidable"],
        counts["positive"],
    )
    for key in (
        "forced",
        "tied cases",
        "positive boundary",
        "radius zero",
        "radius infinite",
    ):
        print(key, counts[key])
    for key, values in training.items():
        print("training", key, "per fit", estimate(values), "total", sum(values))
    print("eligible range", min(training["eligible"]), max(training["eligible"]))
    saving = fmean(fits["calibrated", "saving"])
    work = fmean(training["rows"])
    print("decisions to recover calibration", work / saving if saving > 0 else "never")
    print("rows at 128 deployments", fmean(fits["calibrated", "rows"]) + work / TEST)
    for arm in ARMS:
        print(
            arm,
            *(
                f"{f}={fmean(fits[arm, f]):.9g}"
                for f in ("rows", "visits", "depth", "regret")
            ),
        )
    for a, b in PAIRS:
        print(
            a,
            "-",
            b,
            estimate(fits[a, b]),
            "changed/win/tie/loss",
            *(counts[a, b, k] for k in ("changed", "win", "tie", "loss")),
            "worst",
            worst.get((a, b)),
        )
    for arm in ARMS[2:]:
        print(
            arm,
            "freezes/verifier errors/also true losses",
            counts[arm, "frozen"],
            counts[arm, "verifier error"],
            counts[arm, "verified loss"],
            "erased wins/losses",
            counts[arm, "win", "tie"],
            counts[arm, "loss", "tie"],
            "reversed wins/losses",
            counts[arm, "win", "loss"],
            counts[arm, "loss", "win"],
        )
    for arm in ARMS[3:]:
        control = fits[arm, "random"]
        print(
            arm, "- random", estimate(control) if len(control) == 32 else "infeasible"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    rows = records(args.log)
    cases = [
        [
            "task",
            "stream",
            "offset",
            "reason",
            *ARMS,
            "full_minus_prefix",
            "freeze_minus_full",
        ]
    ]
    for task in TASKS:
        analyze(rows, task, cases)
    assert next(rows, None) is None
    if args.write_index:
        with INDEX.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(cases)
    with INDEX.open(encoding="utf-8") as file:
        assert list(csv.reader(file)) == cases
    print("indexed disagreements", len(cases) - 1)


if __name__ == "__main__":
    main()
