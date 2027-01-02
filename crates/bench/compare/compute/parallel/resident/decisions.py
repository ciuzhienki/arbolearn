"""Pair audited searches by original board index, with no timing replication."""

import math
from fractions import Fraction
from itertools import product

import check
import order
from study import compact, require

INDEX = range(order.BASE, order.LIMIT)


def group(audits, labels):
    runs = {}
    for item in audits.values():
        k = item["n"], item["budget"], item["mode"]
        batch = runs.setdefault(k, {})
        for i in range(item["n"]):
            position = item["start"] + i
            require(position not in batch, "duplicate position")
            output = check.columns(item, i)
            ground = labels[position]
            best = max(ground.values())
            moves = {a for a, v in ground.items() if v == best}
            chosen = output["action"][0]
            trace = tuple(t[i] for t in item["trace"] if t[i] is not None)
            batch[position] = {
                "output": output,
                "trace": trace,
                "truth": ground[chosen],
                "regret": best - ground[chosen],
                "target": math.fsum(output["improved"][a] for a in sorted(moves)),
                "covered": any(output["visits"][a] for a in moves),
            }
    require(
        set(runs) == set(product(order.SHAPES, order.BUDGETS, order.MODES))
        and all(set(b) == set(INDEX) for b in runs.values()),
        "incomplete audited grid",
    )
    return runs


def summary(key, batch):
    n, budget, mode = key
    physical = (budget + 1) * len(batch)
    logical = len(batch) + sum(len(r["trace"]) for r in batch.values())
    terminal = sum(x[-1] for r in batch.values() for x in r["trace"])
    losses = [r["regret"] for r in batch.values()]
    return {
        "n": n,
        "budget": budget,
        "mode": mode,
        "roots": len(batch),
        "return_mean": Fraction(sum(r["truth"] for r in batch.values()), len(batch)),
        "regret": Fraction(sum(losses), len(batch)),
        "optimal": losses.count(0),
        "covered": sum(r["covered"] for r in batch.values()),
        "target_mass": math.fsum(r["target"] for r in batch.values()) / len(batch),
        "severe": losses.count(2),
        "worst": max(losses),
        "waves": physical // n,
        "physical": physical,
        "logical": logical,
        "expansions": logical - len(batch),
        "terminal": terminal,
        "padding": physical - logical,
        "effective_batch": Fraction(logical * n, physical),
    }


def compare(left, right):
    counts = {
        "actions": 0,
        "visits": 0,
        "traces": 0,
        "rows": 0,
        "real_roots": 0,
        "only_left": 0,
        "only_right": 0,
        "changed_events": 0,
    }
    worst = {k: 0.0 for k in check.REALS}
    gap = []
    example = None
    for i in INDEX:
        a, b = left[i], right[i]
        x, y = a["output"], b["output"]
        counts["actions"] += x["action"] != y["action"]
        counts["visits"] += x["visits"] != y["visits"]
        counts["rows"] += len(a["trace"]) != len(b["trace"])
        events = {step[0]: step[1:] for step in a["trace"]}
        other = {step[0]: step[1:] for step in b["trace"]}
        counts["only_left"] += len(events.keys() - other.keys())
        counts["only_right"] += len(other.keys() - events.keys())
        counts["changed_events"] += sum(
            events[v] != other[v] for v in events.keys() & other.keys()
        )
        counts["traces"] += events != other
        same = True
        for k, old in worst.items():
            if compact(x[k]) != compact(y[k]):
                same = False
                worst[k] = max(
                    old, max(abs(v - w) for v, w in zip(x[k], y[k], strict=True))
                )
        counts["real_roots"] += not same
        gap.append(a["regret"] - b["regret"])
        if example is None and (a["trace"] != b["trace"] or x != y or not same):
            example = i
    discrete = not any(counts[k] for k in ("actions", "visits", "traces", "rows"))
    return {
        **counts,
        **{k + "_max": v for k, v in worst.items()},
        "better": sum(x < 0 for x in gap),
        "worse": sum(x > 0 for x in gap),
        "mean_loss": Fraction(sum(gap), len(gap)),
        "worst_loss": max(0, max(gap)),
        "first_difference": example,
        "worst_root": order.BASE + gap.index(max(gap)) if max(gap) > 0 else None,
        "discrete": discrete,
        "identical": discrete and not counts["real_roots"],
    }


def tables(audits, labels):
    runs = group(audits, labels)
    valid = {}
    pairs = []
    for n, budget, (left, right) in product(
        order.SHAPES, order.BUDGETS, order.CONTRASTS
    ):
        comp = compare(runs[n, budget, left], runs[n, budget, right])
        eligible = comp["discrete" if right == "host" else "identical"]
        valid[n, budget, left, right] = eligible
        pairs.append(
            {
                "n": n,
                "budget": budget,
                "left": left,
                "right": right,
                **comp,
                "valid": eligible,
            }
        )
    sizes = [
        {
            "mode": mode,
            "budget": budget,
            **compare(runs[1, budget, mode], runs[32, budget, mode]),
        }
        for budget, mode in product(order.BUDGETS, order.MODES)
    ]
    return {
        "quality.tsv": [summary(key, runs[key]) for key in sorted(runs)],
        "agreement.tsv": pairs,
        "shapes.tsv": sizes,
    }, valid
