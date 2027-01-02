"""Summaries fixed before the two fresh test panels."""

import math
from random import Random
from statistics import fmean

from payoff import CONTROLS, METHODS, PACKETS, PHASES, PRIMARY, check


def table(entries):
    def text(x):
        return format(x, ".10g") if type(x) is float else str(x)

    head = list(entries[0])
    check(all(list(row) == head for row in entries), "summary fields")
    rows = ["\t".join(head)]
    rows.extend("\t".join(map(text, r.values())) for r in entries)
    return "\n".join(rows) + "\n"


def probability(wins, n):
    return sum(math.comb(n, i) for i in range(wins, n + 1)) / 2**n


def interval(data):
    n = len(data)
    rng = Random(20261231)
    samples = sorted(
        math.fsum(data[rng.randrange(n)] for _ in range(n)) / n for _ in range(8192)
    )
    return samples[204], samples[7987]


def game_means(roots, name):
    games = {}
    for row in roots:
        key = row["group"], row["game"]
        block = games.setdefault(key, {})
        phase = row["phase"]
        check(phase not in block, "duplicate evaluation")
        block[phase] = row[name]["loss"]
    check(
        len(games) == 32 and all(set(g) == set(PHASES) for g in games.values()),
        "paired games",
    )
    return {key: fmean(block.values()) for key, block in sorted(games.items())}


def contrast(panel, roots, method, control):
    a = game_means(roots, method)
    b = game_means(roots, control)
    difference = {key: a[key] - b[key] for key in a}
    worst = max(difference, key=difference.get)
    lower, upper = interval(list(difference.values()))
    av, base = fmean(a.values()), fmean(b.values())
    result = {
        "panel": panel,
        "method": method,
        "control": control,
        "ratio": av / base if base else "-",
        "difference": fmean(difference.values()),
        "low": lower,
        "high": upper,
        "wins": sum(x < -1e-12 for x in difference.values()),
        "ties": sum(abs(x) <= 1e-12 for x in difference.values()),
        "worst": difference[worst],
        "group": worst[0],
        "game": worst[1],
    }
    primary = method == PRIMARY and control in CONTROLS
    p = probability(result["wins"], len(a))
    result.update(p=p if primary else "-", adjusted=min(4 * p, 1.0) if primary else "-")
    return result


def summaries(rows, clocks):
    matrix, contrasts, floor, failure, decisions = [], [], [], [], []
    clock = {r["method"]: r["mean_median_ns"] for r in clocks}
    timed = clock[PRIMARY] < min(clock["cyclic"] / 2, clock["paired"] * 3)
    for panel in ("a", "b"):
        group = [r for r in rows if r["group"].startswith(panel)]
        ratios = []
        for stage in (*PHASES, "all"):
            part = [r for r in group if stage == "all" or r["phase"] == stage]
            count = len(part) * PACKETS
            base = fmean(r["anchor"]["loss"] for r in part)
            for method in METHODS:
                worst = max(part, key=lambda r: r[method]["worst"])
                loss = fmean(r[method]["loss"] for r in part)
                matrix.append(
                    {
                        "panel": panel,
                        "phase": stage,
                        "method": method,
                        "packets": count,
                        "mse": loss,
                        "mean_error": fmean(r[method]["mean"] for r in part),
                        "vs_anchor": loss / base if base else "-",
                        "max_abs": worst[method]["worst"],
                        "group": worst["group"],
                        "game": worst["game"],
                        "turn": worst["turn"],
                        "packet": worst[method]["index"],
                        "outside_paid": sum(r[method]["paid"] for r in part)
                        if method not in ("prior", "root", "full")
                        else "-",
                        "outside_global": sum(r[method]["global"] for r in part),
                    }
                )
                if method == PRIMARY and stage != "all":
                    ratios.append(loss <= 1.25 * base)
            floor.append(
                {
                    "panel": panel,
                    "phase": stage,
                    "positions": len(part),
                    "tickets": sum(r["tickets"] for r in part) / count,
                    "longest": max(r["longest"] for r in part),
                    "paid": sum(r["labels"] for r in part) / count,
                    "max_paid": max(r["largest"] for r in part),
                    "up_to_8": sum(r["small"] for r in part),
                    "dense": fmean(r["dense"] for r in part),
                    "biased_floor": fmean(r["biased_floor"] for r in part),
                    "unbiased_floor": fmean(r["unbiased_floor"] for r in part),
                    "winner_risk": fmean(r["winner_risk"] for r in part),
                }
            )
        tests = [contrast(panel, group, PRIMARY, c) for c in CONTROLS]
        contrasts.extend(tests)
        for c in ("cyclic", "set_paired", "set_cyclic", "reverse", "fill", "signed"):
            contrasts.append(contrast(panel, group, PRIMARY, c))
        for m in ("paired", "cyclic", "set_paired", "set_cyclic", "forward", "reverse"):
            contrasts.append(contrast(panel, group, m, "anchor"))
        for control in CONTROLS:
            worst = max(group, key=lambda r: r["excess"][control][0])
            excess, index = worst["excess"][control]
            failure.append(
                {
                    "panel": panel,
                    "control": control,
                    "max_increase": excess,
                    "group": worst["group"],
                    "game": worst["game"],
                    "turn": worst["turn"],
                    "packet": index,
                }
            )
        signal = (
            tests[0]["ratio"] != "-"
            and tests[0]["ratio"] <= 0.9
            and tests[1]["difference"] < 0
        )
        signs = all(v["adjusted"] <= 0.05 for v in tests)
        decisions.append(
            {
                "panel": panel,
                "signal": int(signal),
                "signs": int(signs),
                "phase": int(all(ratios)),
                "clocks": int(timed),
                "pass": int(signal and signs and all(ratios) and timed),
            }
        )
    return {
        "matrix": matrix,
        "games": contrasts,
        "cost": floor,
        "failures": failure,
        "tests": decisions,
    }
