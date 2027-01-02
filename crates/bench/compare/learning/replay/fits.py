"""Summaries for the frozen intervention plan. Use Python's standard library."""

import csv
import math
import statistics
from collections import Counter

from records import NAMES, TASKS

mean = statistics.mean
RULES = (*NAMES, "early", "post", "pair", "export")
VALIDATION = {"early": (0, 1, 2), "post": (0, 1, 2), "pair": (1, 2), "export": (2, 3)}
SCORES = ("quarter", "half", "flat", "average")


def pick(row, key):
    return SCORES[row[key]] if key in VALIDATION else key


def score(row, key):
    return row["scores"][pick(row, key)]


def charges(row, key):
    seen = VALIDATION.get(key, ())
    calls = 1024
    if key == "quarter":
        calls = 256
    if key == "half" or (key == "early" and row[key] == 0):
        calls = 512
        seen = seen[:2]
    extra = sum(row["valid_steps"][i] for i in seen)
    exports = row["weights"]["count"] if key in ("average", "export") else 0
    parameters = row["weights"]["parameters"]
    return {
        "updates": calls,
        "draws": 64 * calls,
        "episodes": 32 * len(seen),
        "extra": extra,
        "simulator": 4096 + extra,
        "test_rows": score(row, key)["steps"],
        "exports": exports,
        "parameter_reads": parameters * exports,
        "parameter_loads": parameters * int(exports != 0),
    }


def avg_rows(vals):
    return {k: mean(d[k] for d in vals) for k in vals[0]}


def paired(values):
    n = len(values)
    return {
        "mean": mean(values),
        "se": statistics.stdev(values) / math.sqrt(n) if n > 1 else None,
        "gains": sum(x > 0 for x in values),
        "ties": values.count(0),
        "losses": sum(x < 0 for x in values),
    }


def contrast(rows, key, reference):
    change = []
    successes = []
    for r in rows:
        a, b = score(r, key), score(r, reference)
        change.append(a["reward"] - b["reward"])
        successes.append(len(b["failed"]) - len(a["failed"]))
    return {"reward": paired(change), "success": paired(successes)}


def mechanism(rows):
    losses = [case for r in rows for case in r["diagnosis"]["cases"]]
    opportunities = [c["op"] for c in losses if c["op"] is not None]
    summary = {
        "lost": len(losses),
        "fits_lost": sum(bool(r["diagnosis"]["cases"]) for r in rows),
        "immediate": len(opportunities),
        "fits_immediate": sum(
            any(c["op"] for c in r["diagnosis"]["cases"]) for r in rows
        ),
        "unresolved": sum(c["barrier"] is None for c in losses),
        "limit_remaining": dict(
            Counter(24 - c["barrier"]["t"] for c in losses if c["barrier"])
        ),
        "extra_simulation": sum(r["diagnosis"]["extra_sim"] for r in rows),
        "extra_q": sum(r["diagnosis"]["extra_q"] for r in rows),
        "trace_steps": sum(r["diagnosis"]["trace_steps"] for r in rows),
    }
    if not opportunities:
        return summary
    skipped = []
    preference = Counter()
    for o in opportunities:
        continuation = o["q"]["flat"][o["action"]]
        stopping = o["q"]["flat"][o["stop"]]
        reverse = o["target"] - o["stop_reward"]
        premium = continuation - o["target"]
        shortfall = o["stop_reward"] - stopping
        assert abs(continuation - stopping - reverse - premium - shortfall) < 1e-10
        skipped.append(
            {
                "stop": o["stop_reward"],
                "continuation": o["target"],
                "q_stop": stopping,
                "q_continue": continuation,
                "stop_shortfall": shortfall,
                "continue_premium": premium,
                "backup_choice_margin": reverse,
                "network_choice_margin": continuation - stopping,
                "direct_gain": o["stop_reward"] - o["observed"],
                "discounted_gain": o["stop_reward"] - o["discounted"],
            }
        )
        for method, scores in o["q"].items():
            choice = max(range(len(scores)), key=scores.__getitem__)
            preference[method] += int(choice in dict(o["stops"]))
    summary.update(avg_rows(skipped))
    summary["readout_stop"] = dict(preference)
    summary["target_prefers_stop"] = sum(
        o["target"] < o["stop_reward"] for o in opportunities
    )
    summary["target_tie"] = sum(o["target"] == o["stop_reward"] for o in opportunities)
    return summary


def residual(rows, key):
    r = [score(x, key)["residual"] for x in rows]
    out = {}
    for i, kind in enumerate(["live", "terminal_positive", "terminal_nonpositive"]):
        active = [d for d in r if d["count"][i] > 0]
        if not active:
            continue
        out[kind] = {
            "n": len(active),
            "rows": mean(d["count"][i] for d in active),
            "bias": mean(d["sum"][i] / d["count"][i] for d in active),
            "rmse": mean(math.sqrt(d["sq"][i] / d["count"][i]) for d in active),
        }
    return out


def task(rows):
    study = {}
    for method in RULES:
        values = [score(r, method) for r in rows]
        stat = {
            "reward": mean(x["reward"] for x in values),
            "success": mean(128 - len(x["failed"]) for x in values),
            "cost": avg_rows([charges(r, method) for r in rows]),
            "vs_flat": contrast(rows, method, "flat"),
            "vs_half": contrast(rows, method, "half"),
            "picks": dict(Counter(pick(r, method) for r in rows)),
        }
        if method in NAMES:
            stat["residual"] = residual(rows, method)
        if method == "export":
            stat["vs_pair"] = contrast(rows, method, "pair")
        if method == "fixed":
            stat["vs_hold"] = contrast(rows, method, "hold")
        study[method] = stat
    if rows[0]["task"] == "braking":
        study["diagnostic"] = mechanism(rows)
    return study


def actual_cost(rows):
    residual_rows = sum(
        4096 + d["residual"]["count"][0] for r in rows for d in r["scores"].values()
    )
    diag = mechanism([r for r in rows if r["task"] == "braking"])
    tests = sum(d["steps"] for r in rows for d in r["scores"].values())
    val = sum(sum(r["valid_steps"]) for r in rows)
    return {
        "datasets": len(rows),
        "collection": 4096 * len(rows),
        "updates": 3584 * len(rows),
        "draws_in_updates": 3584 * 64 * len(rows),
        "valid": val,
        "tests": tests,
        "residual_read_rows": residual_rows,
        "decomposition_steps": diag["trace_steps"] + diag["extra_simulation"],
        "decomposition_q": diag["extra_q"] + diag["trace_steps"],
        "sim_steps": 4096 * len(rows)
        + val
        + tests
        + diag["trace_steps"]
        + diag["extra_simulation"],
    }


def summarize(rows):
    out = {name: task([r for r in rows if r["task"] == name]) for name in TASKS}
    out["actual"] = actual_cost(rows)
    return out


def failures(rows, out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "task",
            "panel",
            "seed",
            "test",
            "method",
            "reference",
            "change",
            "lost",
            "recovered",
        ]
    )
    for row in rows:
        for method, reference in [
            ("flat", "half"),
            *((k, "flat") for k in RULES if k != "flat"),
            ("export", "pair"),
            ("fixed", "hold"),
        ]:
            a, b = score(row, method), score(row, reference)
            change = a["reward"] - b["reward"]
            lost = set(a["failed"]) - set(b["failed"])
            recovered = set(b["failed"]) - set(a["failed"])
            if change < 0 or lost:
                writer.writerow(
                    [
                        row["task"],
                        row["panel"],
                        row["seed"],
                        row["test"],
                        method,
                        reference,
                        change,
                        *(" ".join(map(str, sorted(z))) for z in (lost, recovered)),
                    ]
                )
