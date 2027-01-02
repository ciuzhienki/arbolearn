"""Exact prior scores and bounded information value for the shared Bridge hazard."""

from functools import cache
from itertools import pairwise
from math import comb

from envelope import (
    POLICIES,
    Q,
    bins,
    costs,
    falls,
    rare_oracle,
    require,
    solve,
)

RARE = (Q(1, 500), Q(1, 50))
MIDDLE = (Q(1, 50), Q(3, 25))
DELAYED = (Q(3, 25), Q(9, 20))
BROAD = (RARE[0], DELAYED[1])
PRIORS = {
    "Rare": (RARE,),
    "Middle": (MIDDLE,),
    "Delayed": (DELAYED,),
    "Continuous": (BROAD,),
    "Outer": (RARE, DELAYED),
}


def mean(powers, moments):
    return sum(a * b for a, b in zip(powers, moments[: len(powers)], strict=True))


def point(poly, p):
    return mean(poly, [p**j for j in range(len(poly))])


def powers(prior, count):
    """Moments of an equal mixture of continuous uniform intervals."""
    return [
        sum((b**k - a**k) / ((b - a) * k) for a, b in prior) / len(prior)
        for k in range(1, count + 1)
    ]


def best(moments):
    return min(POLICIES, key=lambda s: mean(costs(s), moments))


def static(prior):
    moments = powers(prior, 10)
    schedule = best(moments)
    return schedule, mean(costs(schedule), moments), mean(falls(schedule), moments)


def information(prior, timed):
    """The continuous priors here have exactly the same conditional rare band."""
    known = costs("SSS")[0]
    mass = 0
    for a, b in prior:
        if a < RARE[1]:
            require(a == RARE[0] and b >= RARE[1], "conditional hazard range")
            mass += (RARE[1] - a) / ((b - a) * len(prior))
    fixed = static(prior)[1]
    if not mass:
        require(fixed == known, "high hazard dominance")
        return Q(0), Q(0)
    lo, hi, _ = rare_oracle(timed)
    return tuple(fixed - ((1 - mass) * known + mass * c) for c in (hi, lo))


@cache
def evidence(prior, n):
    """Joint moments E[p^j 1(K=k)] for each possible count K of falls."""
    require(isinstance(n, int) and n >= 0, "negative number of trials")
    table = powers(prior, n + 10)
    rows = []
    for k in range(n, -1, -1):
        rows.append(tuple(comb(n, k) * v for v in table[k : k + 10]))
        table = [a - b for a, b in pairwise(table)]
    require(sum(m[0] for m in rows) == 1, "sample probability")
    return tuple(reversed(rows))


@cache
def decisions(prior, n):
    """Choose once from the prior and the observed count. The actual p is hidden."""
    return tuple(best(m) for m in evidence(prior, n))


def performance(strategy, prior):
    moments = evidence(prior, len(strategy) - 1)
    return tuple(
        sum(mean(metric(s), m) for s, m in zip(strategy, moments, strict=True))
        for metric in (costs, falls)
    )


@cache
def severe_cut():
    """Locate the only possible crossing of 200 for the eight policies up to .45."""
    for s in POLICIES:
        coef, _ = solve(0, 1, 1, s)
        values = [Q(a, b) for a, b in zip(coef, bins(9), strict=True)]
        require(all(x <= y for x, y in pairwise(values)), "cost monotonicity")
        require((point(costs(s), BROAD[1]) > 200) == (s == "FFF"), "severe support")
    low, high = DELAYED
    require(point(costs("FFF"), low) < 200, "severe cutoff")
    for _ in range(44):
        mid = (low + high) / 2
        if point(costs("FFF"), mid) <= 200:
            low = mid
        else:
            high = mid
    return low, high


def tail_mass(prior, threshold):
    return sum(max(Q(0), b - max(a, threshold)) / (b - a) for a, b in prior) / len(
        prior
    )


def severe_bound(strategy, prior):
    """Conservative model probability. The binomial lower tail decreases with p."""
    last = max((k for k, s in enumerate(strategy) if s == "FFF"), default=-1)
    p = severe_cut()[0]
    mass = tail_mass(prior, p)
    if last < 0 or not mass:
        return Q(0)
    n = len(strategy) - 1
    return mass * sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(last + 1))


def gain(prior, n):
    _, fixed, fall = static(prior)
    policy = decisions(prior, n)
    spent, after = performance(policy, prior)
    return fixed - spent, after - fall


def first_gain(prior, cap):
    """An extra independent draw may be discarded, so maximum return cannot fall."""
    if gain(prior, cap)[0] == 0:
        return None
    lo, hi = 0, cap
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if gain(prior, middle)[0] > 0:
            hi = middle
        else:
            lo = middle
    return hi


def priced(p, fee):
    q = 1 - (1 - p) ** 3
    skill = point(costs("FFF"), p) + fee * sum(q**j for j in range(4))
    basic = costs("SSS")[0] * (1 + fee)
    return skill, basic


def report():
    print("prior fixed return any_fall stationary_gain_interval timed_ceiling_interval")
    for name, law in PRIORS.items():
        schedule, cost, fall = static(law)
        a, b = information(law, False)
        x, y = information(law, True)
        print(
            name,
            schedule,
            f"{-float(cost):.7f} {float(fall):.7f}",
            bounds(a, b),
            bounds(x, y),
        )

    print("prior trials gain delta_any_fall severe_upper_bound")
    for name in ("Rare", "Continuous", "Outer"):
        law = PRIORS[name]
        for n in (24, 96, 192):
            strategy = decisions(law, n)
            benefit, risk = gain(law, n)
            require(0 <= benefit <= information(law, False)[1], "value of samples")
            severe = severe_bound(strategy, law)
            print(
                name,
                n,
                f"{float(benefit):+.7f} {float(risk):+.7f}",
                upper(severe),
            )

    print("first_positive_count_continuous", first_gain((BROAD,), 96))
    print("continuous_96 score_band gain_vs_SSS any_fall")
    for name in ("Rare", "Middle", "Delayed"):
        score, fail = performance(decisions((BROAD,), 96), PRIORS[name])
        print(name, f"{float(costs('SSS')[0] - score):+.7f} {float(fail):.10f}")
    lo, hi = severe_cut()
    print("severe_FFF_above", bounds(lo, hi))
    print(
        "rare_fixed_on_delayed_severe",
        bounds(tail_mass((DELAYED,), hi), tail_mass((DELAYED,), lo)),
    )
    skill, basic = priced(Q(1, 50), Q(1, 10))
    print(
        "lookup_price_0.1_at_0.02 skill_cost primitive_cost",
        f"{float(skill):.7f} {float(basic):.7f}",
    )


def digits(units):
    require(units >= 0, "negative displayed bound")
    return f"{units // 10**9}.{units % 10**9:09d}"


def upper(x):
    return digits(-(-x * 10**9 // 1))


def bounds(low, high):
    return "[" + digits(low * 10**9 // 1) + "," + upper(high) + "]"


if __name__ == "__main__":
    report()
