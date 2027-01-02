"""Enumerate three-stage plans exactly, including the fresh deployment."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from math import comb
from typing import NamedTuple

HALF = Q(1, 2)
DEPLOY = Q(3, 4)
TASKS = {
    "Routing": (Q(1), Q(0)),
    "Weather": (Q(7, 8), Q(3, 8)),
    "Strain": (Q(5, 8), Q(1, 8)),
}
BUDGETS = (2, 4, 8)
CANDIDATES = ("Global", "Local")
FIXED = ("Keep", "Direct", "Stratified")
METHODS = (*CANDIDATES, *FIXED)


def check(condition, message):
    if not condition:
        raise ValueError(message)


@cache
def binomial(n, p):
    check(0 <= p <= 1 and n >= 0, "binomial parameters")
    return tuple(
        (k, comb(n, k) * p**k * (1 - p) ** (n - k))
        for k in range(n + 1)
        if (p > 0 or k == 0) and (p < 1 or k == n)
    )


def success(task):
    high, low = TASKS[task]
    return DEPLOY * high + (1 - DEPLOY) * low


def express(task, method, n):
    """Yield Standard population size, Express terminal estimate, and probability."""
    high, low = TASKS[task]
    if method == "Direct":
        for wins, mass in binomial(n, success(task)):
            yield n, Q(8 * wins, n), mass
        return
    if method == "Stratified":
        h = min(n - 1, round(n * DEPLOY))
        for x, px in binomial(h, high):
            for y, py in binomial(n - h, low):
                yield n, Q(6 * x, h) + Q(2 * y, n - h), px * py
        return

    for k, prior in binomial(n, HALF):
        weight = n + 2 * k
        if method == "Keep":
            for x, px in binomial(k, high):
                for y, py in binomial(n - k, low):
                    yield n, Q(8 * (3 * x + y), weight), prior * px * py
            continue

        # The settlement coin is fresh for every offspring, even those sharing a parent.
        prob = (3 * k * high + (n - k) * low) / weight
        sizes = (
            binomial(2 * n, Q(weight, weight + 2 * n))
            if method == "Global"
            else ((n, Q(1)),)
        )
        for m, pm in sizes:
            for wins, pw in binomial(m, prob):
                yield 2 * n - m, Q(8 * wins, m) if m else None, prior * pm * pw


@cache
def law(task, method, n):
    """Pre-translation settlement estimates. None indicates an extinct branch."""
    check(method in METHODS and task in TASKS and n in BUDGETS, "unregistered case")
    result = defaultdict(int)
    for count, e, mass in express(task, method, n):
        for y, py in binomial(count, HALF):
            standard = 4 + Q(2 * y, count) if count else None
            result[standard, e] += mass * py
    check(sum(result.values()) == 1, "particle distribution")
    return dict(result)


def retained(n, method):
    """Expected fraction of distinct second-stage parents represented at settlement."""
    if method not in CANDIDATES:
        return Q(1)
    answer = 0
    for k, prob in binomial(n, HALF):
        d = n + 2 * k
        size = n if method == "Local" else 2 * n
        weight = d if method == "Local" else d + 2 * n
        groups = (
            (n, Q(1, n) if method == "Local" else Q(2, weight)),
            (k, Q(3, weight)),
            (n - k, Q(1, weight)),
        )
        answer += prob * sum(
            count * (1 - (1 - p) ** size) for count, p in groups if count
        )
    return answer / (2 * n)


class Result(NamedTuple):
    reward: Q
    failure: Q
    choose_express: Q
    missing: Q
    bias_standard: Q
    bias_express: Q
    gap_mse: Q


def terminal(value, offset, h):
    """Undo the common scale of the three-depth average for a greedy comparison."""
    if value is None:
        return h
    running = (2 * h + value + offset) / 3
    return 3 * running - 2 * h


@cache
def score(task, method, n, offset=0, h=4):
    chance = success(task)
    select = missing = bias_s = bias_e = mse = 0
    for (s, e), mass in law(task, method, n).items():
        missing += mass * (s is None or e is None)
        standard = terminal(s, offset, h)
        express_value = terminal(e, offset, h)
        error_s = standard - (5 + offset)
        error_e = express_value - (8 * chance + offset)
        bias_s += mass * error_s
        bias_e += mass * error_e
        mse += mass * (error_e - error_s) ** 2
        select += mass * (
            HALF if standard == express_value else int(standard < express_value)
        )
    # Real execution redraws both the continuation action and the settlement.
    reward = offset + (1 - select) * 5 + select * chance * 8
    return Result(reward, select * (1 - chance), select, missing, bias_s, bias_e, mse)


def average(method, n):
    return sum(score(t, method, n).reward for t in TASKS) / len(TASKS)


def reference(n):
    return max(FIXED, key=lambda method: average(method, n))


def compare(method, n):
    control = reference(n)
    pairs = [(score(t, method, n), score(t, control, n)) for t in TASKS]
    gain = average(method, n) - average(control, n)
    worst = min(x.reward - y.reward for x, y in pairs)
    risk = max(x.failure - y.failure for x, y in pairs)
    return (
        gain,
        worst,
        risk,
        gain >= Q(1, 100) and worst >= -Q(1, 50) and risk <= Q(1, 100),
    )


def variance_change(task, n):
    """Post hoc identity for Local minus Keep. Both have the same conditional means."""
    high, low = TASKS[task]
    between = 3 * (8 * (high - low)) ** 2
    within = 64 * (6 * high * (1 - high) - 2 * low * (1 - low))
    factor = sum(p * k * (n - k) / (n * (n + 2 * k) ** 2) for k, p in binomial(n, HALF))
    return between - within, factor * (between - within)


def numbers(*values):
    return " ".join(f"{float(v):.7f}" for v in values)


def main():
    optimum = sum(max(5, 8 * success(t)) for t in TASKS) / len(TASKS)
    print("n method mean_return loss_of_root distinct_parents")
    for n in BUDGETS:
        for m in METHODS:
            print(
                n,
                m,
                numbers(average(m, n), score("Routing", m, n).missing, retained(n, m)),
            )
        control = reference(n)
        print("strongest", control, "headroom", numbers(optimum - average(control, n)))
        for method in CANDIDATES:
            gain, worst, risk, passed = compare(method, n)
            print(
                method,
                "mean_gain worst_gain max_risk_change",
                numbers(gain, worst, risk),
                passed,
            )

    print("n task method return failure prob_express missing bias_s bias_e gap_mse")
    for n in BUDGETS:
        for task in TASKS:
            for method in METHODS:
                result = score(task, method, n)
                print(n, task, method, numbers(*result))
                for shift in (-10, 10):
                    shifted = score(task, method, n, shift, 4 + shift)
                    check(
                        shifted._replace(reward=shifted.reward - shift) == result,
                        "aligned estimates",
                    )
    print("n task Global net_returns_at_minus10_0_plus10_with_fixed_h")
    for n in BUDGETS:
        for task in TASKS:
            print(
                n,
                task,
                numbers(
                    *(score(task, "Global", n, c).reward - c for c in (-10, 0, 10))
                ),
            )
    print("post_hoc task sign_factor local_minus_keep_mse_at_2_4_8")
    for task in TASKS:
        differences = []
        for n in BUDGETS:
            factor, difference = variance_change(task, n)
            check(
                score(task, "Local", n).gap_mse - score(task, "Keep", n).gap_mse
                == difference,
                "variance identity",
            )
            differences.append(difference)
        print(task, factor, numbers(*differences))
    for method in CANDIDATES:
        count = sum(compare(method, n)[-1] for n in BUDGETS)
        print(method, count, "qualifying budgets", "advance" if count >= 2 else "stop")


if __name__ == "__main__":
    main()
