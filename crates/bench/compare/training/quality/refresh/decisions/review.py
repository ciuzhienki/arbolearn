"""Check every concealed-seed fit and compare paired policies, offline."""

import hashlib
import json
import lzma
import math
import statistics as st
import struct
import sys
from collections import defaultdict
from itertools import combinations, pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from training.quality.refresh.decisions.collect import CLOCKS, LOSSES, cases
from training.quality.refresh.periods.review import oracle, score
from training.quality.refresh.review import require

TOL = 1e-10
Z = st.NormalDist().inv_cdf(1 - 0.05 / 18)
PRIMARY = (
    ("huber", "stable", "14"),
    ("huber", "stable", "28"),
    ("ranking", "28", "huber"),
)
REFERENCES = ("14", "28", "reverse", "huber")
MEASURES = (
    "mean",
    "start",
    "q_rmse",
    "optimal",
    "regret",
    "concordance",
    "gap",
    "gap_mae",
    "huber",
    "objective",
    "late_huber",
    "late_objective",
    "copies",
    "unstable",
)
COMPARISONS = (
    "delta",
    "se",
    "wins",
    "ties",
    "losses",
    "lower",
    "better",
    "worse",
    "other_lower",
    "other_better",
    "other_worse",
)


def seeds():
    content = (HERE / "seeds.tsv").read_bytes()
    digest = (HERE / "commitment.sha256").read_text().split()[0]
    require(hashlib.sha256(content).hexdigest() == digest, "seed commitment")
    bases = []
    for name, line in zip(("a", "b"), content.decode().splitlines(), strict=True):
        label, first, model, n = line.split("\t")
        require(label == name and n == "128", "panel")
        pair = int(first), int(model)
        bases.extend(pair)
        require(
            all(x in range(1000000000, 9000000000, 10000) for x in pair), "base range"
        )
        yield label, (*pair, int(n))
    require(len(set(bases)) == 4, "overlapping seed panels")


def decisions(rows):
    """Score in legal order. A predicted tie receives half pair credit.
    Optimality accepts every true maximizer, even if the order differs.
    """
    regret = []
    concordant = []
    gaps = []
    errors = []
    for q, truth in rows:
        require(len(q) == len(truth) and q, "mask length")
        selected = q.index(max(q))
        regret.append(max(truth) - truth[selected])
        if len(q) >= 2:
            top, second = sorted(q, reverse=True)[:2]
            best, runner = sorted(truth, reverse=True)[:2]
            gaps.append(top - second)
            errors.append(abs((top - second) - (best - runner)))
        for i, j in combinations(range(len(q)), 2):
            gap = truth[i] - truth[j]
            if abs(gap) > TOL:
                concordant.append(
                    0.5 if q[i] == q[j] else float((q[i] - q[j]) * gap > 0)
                )
    return {
        "optimal": st.fmean(r <= TOL for r in regret),
        "regret": st.fmean(regret),
        "concordance": st.fmean(concordant) if concordant else None,
        "gap": st.fmean(gaps) if gaps else None,
        "gap_mae": st.fmean(errors) if errors else None,
    }


def copies(clock, steps, unstable, states, stable):
    if clock == "stable":
        times = []
        last = 0
        for t, count in zip(
            range(7, steps + 1, 7), unstable[: steps // 7], strict=True
        ):
            age = t - last
            if age >= 28 or (age >= 14 and count * 3 <= states):
                times.append(t)
                last = t
        return times
    if clock == "reverse":
        result = []
        for previous, now in pairwise(reversed([0, *stable])):
            result.append((result[-1] if result else 0) + previous - now)
        return result
    n = int(clock)
    return list(range(n, steps + 1, n))


def check_clock(arm, loss, clock, steps, states, stable):
    unstable = arm["unstable"]
    require(
        len(unstable) == (steps + 6) // 7
        and all(type(n) is int and 0 <= n <= states for n in unstable),
        "probe count",
    )
    require(
        arm["copies"] == copies(clock, steps, unstable, states, stable), "copy schedule"
    )
    require(len(arm["first"]) == 7, "prefix")
    for item in [*arm["first"], arm["mean"], arm["tail"]]:
        require(
            len(item) == 2 and all(math.isfinite(x) and x >= 0 for x in item),
            "training loss",
        )
        raw, objective = item
        if loss == "huber":
            require(raw == objective, "Huber mismatch")
        elif loss == "ranking":
            require(objective >= raw, "negative ranking penalty")
        else:
            require(objective >= raw * 0.25, "missing anchor")


def check_values(task, arm, order):
    _, live, truth = oracle(task)
    choices = []
    squared = []
    rows = []
    for s, q in zip(live, arm["values"], strict=True):
        require(len(q) == len(order[s]) and all(math.isfinite(x) for x in q), "values")
        require(
            tuple(q) == struct.unpack(f"<{len(q)}f", struct.pack(f"<{len(q)}f", *q)),
            "precision",
        )
        exact = [truth[s][a] for a in order[s]]
        rows.append((q, exact))
        choices.append(order[s][q.index(max(q))])
        squared.extend((x - y) ** 2 for x, y in zip(q, exact, strict=True))
    result = {
        **score(task, tuple(choices)),
        **decisions(rows),
        "q_rmse": math.sqrt(st.fmean(squared)),
    }
    for key in ("mean", "start", "q_rmse"):
        require(abs(result[key] - arm["quality"][key]) < 3e-9, "independent " + key)
    return result


def check(row, case):
    spec, seed = case
    require(row["spec"] == spec and row["model_seed"] == seed, "request mismatch")
    task = spec["task"]
    edges, live, _ = oracle(task)
    require(row["live"] == live, "live")
    for menu, actions in zip(row["legal"], edges, strict=True):
        require(sorted(menu) == list(range(len(actions))), "legal order")
    require(set(row["arms"]) == set(LOSSES), "loss arms")
    output = {}
    for loss, arms in row["arms"].items():
        require(set(arms) == set(CLOCKS), "clocks")
        for clock, arm in arms.items():
            check_clock(
                arm, loss, clock, spec["steps"], len(live), arms["stable"]["copies"]
            )
            require(
                arm["first"] == arms["7"]["first"]
                and arm["unstable"][0] == arms["7"]["unstable"][0],
                "first block changed",
            )
            if clock != "7":
                require(
                    arm["unstable"][:2] == arms["14"]["unstable"][:2], "pre-copy probe"
                )
            if arm["copies"] == arms["stable"]["copies"]:
                require(arm == arms["stable"], "identical schedules diverged")
            metrics = check_values(task, arm, row["legal"])
            metrics.update(
                huber=arm["mean"][0],
                objective=arm["mean"][1],
                late_huber=arm["tail"][0],
                late_objective=arm["tail"][1],
                copies=len(arm["copies"]),
                unstable=st.fmean(arm["unstable"]) / len(live),
            )
            output[loss, clock] = metrics
    return output


def groups():
    records = defaultdict(list)
    for name, args in seeds():
        with lzma.open(HERE / f"{name}.jsonl.xz") as stream:
            for line, case in zip(stream, cases(*args), strict=True):
                spec = case[0]
                row = check(json.loads(line), case)
                for panel in (name, "both"):
                    records[panel, spec["task"], spec["method"]].append(row)
    return records


def contrast(pairs):
    deltas = []
    lower = better = worse = other_lower = other_better = other_worse = 0
    for a, b in pairs:
        diff = a["mean"] - b["mean"]
        deltas.append(diff)
        if a["late_huber"] < b["late_huber"]:
            lower += 1
            better += int(diff > TOL)
            worse += int(diff < -TOL)
        if b["late_huber"] < a["late_huber"]:
            other_lower += 1
            other_better += int(diff < -TOL)
            other_worse += int(diff > TOL)
    wins = sum(x > TOL for x in deltas)
    losses = sum(x < -TOL for x in deltas)
    return (
        st.fmean(deltas),
        st.stdev(deltas) / math.sqrt(len(deltas)),
        wins,
        len(deltas) - wins - losses,
        losses,
        lower,
        better,
        worse,
        other_lower,
        other_better,
        other_worse,
    )


def compare(rows, loss, clock, ref):
    target = ("huber", clock) if ref == "huber" else (loss, ref)
    return contrast((r[loss, clock], r[target]) for r in rows)


def summary(records):
    for (panel, task, method), rows in sorted(records.items()):
        for loss in LOSSES:
            for clock in CLOCKS:
                metrics = [row[loss, clock] for row in rows]
                avgs = [st.fmean(x[k] for x in metrics) for k in MEASURES]
                goals = [
                    st.fmean(x[k] for x in metrics) if task == "cliff" else ""
                    for k in ("reset_goal", "other_goals")
                ]
                results = {ref: compare(rows, loss, clock, ref) for ref in REFERENCES}
                primary = []
                for ref, res in results.items():
                    if (
                        method == "double"
                        and panel == "both"
                        and (loss, clock, ref) in PRIMARY
                    ):
                        delta, se = res[:2]
                        lo, hi = delta - Z * se, delta + Z * se
                        agree = all(
                            compare(records[p, task, method], loss, clock, ref)[0] > 0
                            for p in ("a", "b")
                        )
                        primary.extend([lo, hi, int(lo > 0 and agree)])
                    else:
                        primary.extend(["", "", ""])
                yield (
                    panel,
                    task,
                    method,
                    loss,
                    clock,
                    len(rows),
                    *avgs,
                    *goals,
                    *(x for comparison in results.values() for x in comparison),
                    *primary,
                )


def main():
    cols = [
        "panel",
        "task",
        "method",
        "loss",
        "clock",
        "n",
        *MEASURES,
        "reset_goal",
        "other_goals",
        *(f"vs_{ref}_{metric}" for ref in REFERENCES for metric in COMPARISONS),
        *(
            f"vs_{ref}_{metric}"
            for ref in REFERENCES
            for metric in ("lo", "hi", "improved")
        ),
    ]
    print(*cols, sep="\t")
    for row in summary(groups()):
        require(len(row) == len(cols), "table shape")
        print(*(f"{v:.10g}" if isinstance(v, float) else v for v in row), sep="\t")


if __name__ == "__main__":
    main()
