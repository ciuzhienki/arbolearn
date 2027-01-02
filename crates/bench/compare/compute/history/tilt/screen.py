# usage: python3 -BS screen.py
"""Exact equal-return comparisons for two common-action problems."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from math import comb, lcm

COST = {"One": 1, "Pair": 2, "Independent": 2, "Fixed2": 4, "Fixed4": 8, "Random": 4}
HALF = Q(1, 2)


def states(law):
    """Return the row law conditional on the positive orientation."""
    if law == "Contrast":
        return [(Q(3, 4), Q(3, 4), Q(1, 4)), (Q(1, 4), Q(1, 4), Q(3, 4))]
    if law == "Offset":
        return [(HALF, Q(3, 8), Q(1, 8)), (HALF, Q(7, 8), Q(5, 8))]
    raise ValueError(law)


def product(k, r, m):
    return (1 + (2 * r - 1) / m) ** k


def evidence(rows, rule):
    """Aggregate possible differences at one state with the exact probabilities."""
    result = Counter()
    for p, left, right in rows:
        if rule == "One":
            result[2 * left - 1] += p / 2
            result[1 - 2 * right] += p / 2
        elif rule == "Pair":
            result[left - right] += p
        elif rule == "Independent":
            result[0] += p / 2
            result[2 * (left - right)] += p / 2
        elif rule == "Random":
            for k in range(5):
                result[product(k, left, 2) - product(4 - k, right, 2)] += (
                    p * comb(4, k) / 16
                )
        else:
            m = COST[rule] // 2
            result[product(m, left, m) - product(m, right, m)] += p
    if sum(result.values()) != 1:
        raise ValueError("incomplete state law")
    return result


def integrate(law, n):
    """Integer lattice convolution. The grid size follows from the input fractions."""
    scale = lcm(*(Q(k).denominator for k in law))
    denom = lcm(*(v.denominator for v in law.values()))
    kernel = [(int(k * scale), int(v * denom)) for k, v in law.items()]
    totals = {0: 1}
    for _ in range(n):
        updated = defaultdict(int)
        for total, count in totals.items():
            for step, weight in kernel:
                updated[total + step] += count * weight
        totals = updated
    mass = denom**n
    if sum(totals.values()) != mass:
        raise ValueError("probability lost")
    wins = sum(value for k, value in totals.items() if k > 0)
    ties = totals.get(0, 0)
    return Q(2 * wins + ties, 2 * mass), Q(ties, mass)


def likelihood(n):
    """Accuracy of the Bayes rule given n independent signs in Contrast."""
    win = sum(comb(n, k) * 3**k for k in range(n // 2 + 1, n + 1))
    tie = 0 if n % 2 else comb(n, n // 2) * 3 ** (n // 2)
    return Q(2 * win + tie, 2 * 4**n)


def comparisons():
    for law in ("Contrast", "Offset"):
        for budget in (8, 16, 32):
            ceiling = likelihood(budget) if law == "Contrast" else Q(1)
            for rule, cost in COST.items():
                n, remainder = divmod(budget, cost)
                if remainder:
                    raise ValueError("partial state")
                accuracy, tie = integrate(evidence(states(law), rule), n)
                if accuracy > ceiling:
                    raise ValueError("information bound violated")
                yield law, budget, rule, n, accuracy, tie, ceiling


def main():
    print(
        "law",
        "calls",
        "rule",
        "states",
        "accuracy",
        "tie",
        "return",
        "regret",
        "upper",
        "attained",
        sep="\t",
    )
    for law, budget, rule, n, accuracy, tie, ceiling in comparisons():
        values = (accuracy, tie, Q(3, 8) + accuracy / 4, (1 - accuracy) / 4, ceiling)
        print(
            law,
            budget,
            rule,
            n,
            *(f"{float(v):.10f}" for v in values),
            int(accuracy == ceiling),
            sep="\t",
        )


if __name__ == "__main__":
    main()
