"""Independently check first estimates, prior weights, and decisions on the mixed tree."""

import math

from review import CLIFF, TOL, require


def ordered_sum(values):
    # Match a sequential fold even on Python versions with compensated sum().
    result = 0.0
    for x in values:
        result += x
    return result


def spread(actions, column):
    """Return the norm of the centered changes. The width cancels in a ratio."""
    changes = [a[column] - a["first"] for a in actions]
    mean = ordered_sum(changes) / len(actions)
    return math.sqrt(ordered_sum((v - mean) * (v - mean) for v in changes))


def response(leaders):
    base = spread(leaders, "ordinary")
    if not base:
        return 1.0, True
    return min(1.0, spread(leaders, "mixed") / base), False


def greedy(actions, column):
    peak = max(a[column] for a in actions)
    return min(a["id"] for a in actions if peak - a[column] <= TOL)


def check_prior(actions, trust):
    # The fitted dynamics and critic supply both the first prediction and the calibrated prior.
    by_id = sorted(actions, key=lambda a: a["id"])
    f = [a["first"] for a in by_id]
    mean = ordered_sum(f) / len(f)
    sd = math.sqrt(ordered_sum((x - mean) * (x - mean) for x in f) / len(f))
    weights = [math.exp(trust * (x - max(f)) / sd) if sd else 1.0 for x in f]
    for a, w in zip(by_id, weights, strict=True):
        require(
            abs(a["prior"] - w / math.fsum(weights)) < 2**-22,
            "first estimate disagrees with prior",
        )


def check_score(leaders, chosen, scale, weight):
    origin = leaders[0]["mixed"]
    scores = {}
    for a in leaders:
        q = a["mixed"] - origin
        logit = weight * math.log(a["prior"])
        scores[a["id"]] = (
            math.fma(scale, q, logit) if hasattr(math, "fma") else scale * q + logit
        )
    require(
        chosen in scores and all(map(math.isfinite, scores.values())), "invalid leader"
    )
    require(
        max(scores.values()) - scores[chosen] <= TOL * (1 + abs(scores[chosen])),
        "wrong score winner",
    )
    if weight < 1 and hasattr(math, "fma"):
        require(max(scores, key=scores.get) == chosen, "wrong order for tied leaders")


def check_trace(task, state, trace, fit, previous=None):
    sid, raw_scale, raw_weight, *fields = trace.split(":")
    scale, weight = float(raw_scale), float(raw_weight)
    require(int(sid) == state, "wrong state")
    require(math.isfinite(scale) and scale > 0 and 0 <= weight <= 1, "bad multiplier")
    width = 8 if task == "Contracts" else 4
    require(len(fields) == width * 6, "incomplete actions")
    actions = []
    for i in range(0, len(fields), 6):
        action, n, p, f, ordinary, mixed = fields[i : i + 6]
        row = {
            "id": int(action),
            "visits": int(n),
            "prior": float(p),
            "first": float(f),
            "ordinary": float(ordinary),
            "mixed": float(mixed),
        }
        require(all(map(math.isfinite, row.values())), "nonfinite action")
        require(row["visits"] > 0 and row["prior"] > 0, "empty action")
        if previous is not None:
            for name, code in (("visits", "n"), ("prior", "p"), ("mixed", "q")):
                require(
                    row[name] == float(previous[code + action]),
                    "changed recorded action",
                )
        actions.append(row)
    require({a["id"] for a in actions} == set(range(width)), "invalid action IDs")
    require(sum(a["visits"] for a in actions) == 128, "wrong budget")
    require(
        abs(math.fsum(a["prior"] for a in actions) - 1) <= 2**-24, "wrong prior mass"
    )
    check_prior(actions, fit["trust"])
    most = max(a["visits"] for a in actions)
    leaders = [a for a in actions if a["visits"] == most]
    expected, flat = response(leaders)
    require(abs(weight - expected) <= 1e-12, "wrong response")
    if previous is not None:
        require(scale == float(previous["scale"]), "changed multiplier")
    picks = {a: int(fit["p" + a][state]) for a in ("MP", "MA", "MQ", "MV", "MD")}
    for arm, eligible, column in (
        ("MA", actions, "ordinary"),
        ("MQ", actions, "mixed"),
        ("MV", leaders, "mixed"),
    ):
        require(greedy(eligible, column) == picks[arm], "wrong greedy control")
    check_score(leaders, picks["MP"], scale, 1.0)
    check_score(leaders, picks["MD"], scale, weight)
    require(weight < 1 or picks["MD"] == picks["MP"], "changed play at unit weight")
    if picks["MD"] != picks["MP"]:
        by_id = {a["id"]: a for a in leaders}
        before, after = by_id[picks["MP"]], by_id[picks["MD"]]
        require(
            after["mixed"] >= before["mixed"] and after["prior"] <= before["prior"],
            "switch contradicts the smaller prior weight",
        )
    return {
        "state": state,
        "scale": scale,
        "weight": weight,
        "flat": flat,
        "picks": picks,
        "actions": actions,
    }


def verify(task, fit, old_choices):
    seed = fit["seed"]
    changes = [
        s for s, (a, b) in enumerate(zip(fit["pMP"], fit["pMD"], strict=True)) if a != b
    ]
    require(len(changes) == fit["changes"], "wrong number of changes")
    diagnostic = task == "Cliff" and seed in CLIFF
    expected = list(range(37)) if diagnostic else changes
    traces = fit["traces"].split("|") if fit["traces"] else []
    evidence = []
    for state, trace in zip(expected, traces, strict=True):
        old = old_choices[seed, state] if diagnostic else None
        evidence.append(check_trace(task, state, trace, fit, old))
    roots = fit["roots"]
    n = fit["reduced"] - sum(x["weight"] < 1 for x in evidence)
    m = fit["flat"] - sum(x["flat"] for x in evidence)
    hidden = roots - len(evidence)
    require(n >= 0 and m >= 0 and n + m <= hidden, "inconsistent reductions")
    total = fit["weight"] - math.fsum(x["weight"] for x in evidence)
    require(hidden - n - TOL <= total <= hidden + TOL, "inconsistent weight sum")
    return evidence
