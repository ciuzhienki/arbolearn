"""Check two calculations on a dense menu. Return only derived per-root statistics."""

from math import exp, fsum, isfinite
from pathlib import Path

import oracle
from plans import REF, baselines, legal, reserve
from positions import BETAS, COUNTS, Q, expect, weights

# isort: split
import snis

expect(Path(snis.__file__).resolve().parent == REF, "unexpected importance module")


def close(a, b):
    expect(abs(a - b) <= 2e-11, "analytical discrepancy")


def checked(p, q, order, beta, k):
    """Reconcile the two oracles before aggregating anything."""
    lo, hi, s = weights(p, q, beta)
    ref = oracle.check(p, q, beta, k)
    expect(
        s == ref["scores"]
        and all(x == px * ref["lo"] for x, px in zip(lo, p, strict=True))
        and all(x == px * ref["hi"] for x, px in zip(hi, p, strict=True)),
        "posterior rounding",
    )
    alt = baselines.moments(lo, hi, s, k)
    alt.update(baselines.estimates(p, s, k, alt["queries"]))
    for name, value in alt.items():
        if name in ("h", "queries", "head_cost"):
            expect(ref[name] == value, "cost discrepancy")
        else:
            close(ref[name], value)
    expect(reserve(p, lo, hi, order, k) == ref["h"], "reservation discrepancy")
    return ref


def normalize(w):
    mass = sum(w)
    return [x / mass for x in w]


def mix(f, x, y):
    return [(1 - f) * a + f * b for a, b in zip(x, y, strict=True)]


def offset(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def dot(x, y):
    return fsum(a * b for a, b in zip(x, y, strict=True))


def distance(x, y):
    delta = offset(x, y)
    return dot(delta, delta)


def project(p, scores, order, h, *, tail=True):
    if not h:
        expect(tail, "empty restriction")
        return p
    top = order[:h]
    mass = fsum(p[i] for i in top) if tail else 1
    scale = sum(scores[i] for i in top)
    ans = list(p) if tail else [0.0] * len(scores)
    for i in top:
        ans[i] = scores[i] / scale * mass
    return ans


def outcome(law, money, payoff, best, sampled, mode):
    close(fsum(law), 1)
    expect(min(law) >= 0, "not a policy")
    value = dot(law, payoff)
    hit = fsum(a for a, z in zip(law, payoff, strict=True) if z == best)
    return {
        "successor_requests": float(money),
        "value": value,
        "regret": best - value,
        "hit": hit,
        "gain": value - sampled,
        "vs_mode": value - mode,
    }


def examine(p, q, beta, k):
    n = len(p)
    order = sorted(range(n), key=lambda i: (-p[i], i))
    ref = checked(p, q, order, beta, k)
    s = ref["scores"]
    prior = normalize(p)
    pi = normalize(s)
    delta = offset(pi, prior)
    payoff = [x / Q for x in q]
    ideal = normalize([x * exp(beta * y) for x, y in zip(p, payoff, strict=True)])
    importance = snis.snis(p, ref["factors"], q, ref["queries"])
    mean = importance["mean"]
    value = dot(prior, payoff)
    mode = payoff[order[0]]
    best = max(payoff)
    h = ref["h"]
    prefix = project(prior, s, order, h)
    short = project(prior, s, order, min(n, 16), tail=False)
    cost = float(ref["queries"])
    policies = {
        "prior": (prior, 0),
        "mode": ([int(i == order[0]) for i in range(n)], 0),
        "prefix": (prefix, ref["head_cost"]),
        "top16": (short, min(n, 16)),
        "importance": (mean, cost),
        "target": (pi, cost),
        "best": ([int(i == payoff.index(best)) for i in range(n)], n),
    }
    results = {
        label: outcome(law, rows, payoff, best, value, mode)
        for label, (law, rows) in policies.items()
    }
    close(value, ref["prior_q"])
    close(mode, ref["greedy_prior_q"])
    close(results["prefix"]["value"], ref["head_q"])
    close(results["target"]["value"], ref["target_q"])
    close(results["importance"]["gain"], importance["lift"])
    expect(
        -2e-11 <= importance["lift"] <= ref["target_q_gain"] + 2e-11, "importance lift"
    )
    m = ref["label_h"]
    first = project(prior, s, order, m)
    extra = project(prior, s, order, min(n, m + 1))
    chance = float(ref["queries"] - m)
    blend = mix(chance, first, extra)
    skip = mix(ref["dense_rate"], prior, pi)
    check_errors = {
        "prior_mse": dot(delta, delta),
        "head_mse": distance(prefix, pi),
        "label_head_mse": distance(first, pi),
        "interpolated_head_mse": (1 - chance) * distance(first, pi)
        + chance * distance(extra, pi),
        "mixed_mse": (1 - ref["dense_rate"]) * distance(prior, pi),
        "sample_mse": (1 - dot(pi, pi)) / k,
    }
    for field, error in check_errors.items():
        close(ref[field], error)
    close(distance(mean, pi), importance["bias2"])
    expect(importance["mse"] + 2e-11 >= importance["bias2"], "negative variance")
    controls = {
        "prior": (prior, 0, ref["prior_mse"]),
        "sample": (pi, cost, ref["sample_mse"]),
        "tickets": (pi, cost, ref["teacher_mse"]),
        "prefix": (prefix, ref["head_cost"], ref["head_mse"]),
        "label": (first, m, ref["label_head_mse"]),
        "interpolate": (blend, cost, ref["interpolated_head_mse"]),
        "mixture": (skip, cost, ref["mixed_mse"]),
        "signed": (pi, cost, ref["corrected_mse"]),
        "importance": (mean, cost, importance["mse"]),
    }
    learning = {}
    for label, (law, rows, mse) in controls.items():
        b2 = distance(law, pi)
        learning[label] = {
            "successor_requests": float(rows),
            "mse": mse,
            "bias2": b2,
            "variance": max(0.0, mse - b2),
            "alignment": dot(offset(law, prior), delta),
        }
    expect(not importance["dense_limit"] or n == 1, "unexpected full menu")
    budget = {
        "legal": n,
        "successor_requests": cost,
        "fraction": cost / n,
        "bound": ref["tickets"],
        "h": h,
        "p_head": ref["head_mass"],
        "pi_head": ref["target_mass"],
        "head_slack": ref["head_budget_room"],
        "proposals": (importance["m"] or n) + (importance["mix"] or 0),
        "tv": fsum(abs(x) for x in offset(ideal, pi)) / 2,
        "q_round": abs(dot(offset(ideal, pi), payoff)),
        "inclusion_floor": ref["inclusion_floor"],
        "support_floor": ref["support_floor"],
        "signed_negative": int(not ref["simplex_ok"]),
        "signed_uncertain": int(not ref["simplex_certified"]),
        "target_objective": ref["target_objective"],
        "head_objective": ref["head_objective"],
    }
    expect(all(map(isfinite, budget.values())), "nonfinite budget")
    return {
        "beta": beta,
        "k": k,
        "budget": budget,
        "quality": results,
        "learning": learning,
    }


def menu(entry):
    (game, phase), (policy, data) = entry
    idx = legal(policy)
    expect(set(idx) == set(data), "incomplete menu")
    p = tuple(policy[i] for i in idx)
    q = tuple(data[i] for i in idx)
    return [
        {"game": game, "phase": phase, **examine(p, q, beta, k)}
        for beta in BETAS
        for k in COUNTS
    ]
