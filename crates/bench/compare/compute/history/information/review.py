"""Bound the value of learning hidden frequencies. No sampling or training."""

import math
import sys
from fractions import Fraction as F
from functools import cache
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signals():
    """Two indistinguishable worlds under A. B distinguishes them."""
    worlds = ((F(1, 5), F(3, 10), F(1, 2)), (F(1, 5), F(1, 20), F(3, 4)))
    safe = F(1, 4)
    for a, middle, b in worlds:
        require(1 - a - b == middle, "signals")
    p = worlds[0][0]
    require(worlds[1][0] == p, "different A")
    up = worlds[0][1] - safe
    down = safe - worlds[1][1]
    play = up / (up + down)
    regret = down * play
    # Stop observing A on a first hit. Otherwise observe it twice.
    frequency = p + (1 - p) * p / 2
    require(regret == up * (1 - play), "unequal regret")
    return play, regret, frequency


def inventory():
    """Use the earlier public equations and linear solver, without any logs."""
    sys.path.insert(0, str(HERE.parent / "eligibility"))
    import law

    start = law.START[1]
    offset = 0.3 * sum(law.DEMAND) / len(law.DEMAND) / 0.01
    # Plan under a uniform demand prior. Sold units and the known costs suffice.
    menus = []
    for stock, menu in enumerate(law.outcomes(1)):
        rows = []
        for order, draws in enumerate(menu):
            units = stock + order
            uniform = [0.0] * 14
            for demand in range(5):
                sold = min(units, demand)
                left = units - sold
                cents = 130 * sold - 55 * order - 15 * left - 20 * (order > 0)
                uniform[left] += 0.99 / 5
                uniform[-1] += cents / 500
                for ticket, actual in enumerate(law.DEMAND):
                    if actual == demand:
                        require(draws[ticket] == (left, cents - 30 * demand), "reward")
            rows.append(uniform)
        menus.append(rows)
    # Iterate until the chosen policy solves its own greedy equations.
    policy = (0,) * len(menus)
    for _ in range(100):
        v = law.solve([row[i] for row, i in zip(menus, policy, strict=True)])
        scores = [[law.apply(action, v) for action in row] for row in menus]
        if max(abs(max(row) - x) for row, x in zip(scores, v, strict=True)) < 1e-10:
            return offset, law.value(1, policy)[start], law.optimum(1)[0][start]
        policy = tuple(row.index(max(row)) for row in scores)
    raise ValueError("inventory did not converge")


# The airline example in the README. Index states in AB, AC, BC order.
STATES = tuple(product(range(11), range(6), range(6)))
SHARES = (F(1, 5), F(3, 10), F(1, 2))
# Per group, two fares, two preference weights, and the weight of no purchase.
GROUPS = ((600, 300, 5, 8, 2), (1200, 800, 10, 5, 5), (800, 500, 5, 10, 10))
SALE = tuple(F(a + b, a + b + c) for _, _, a, b, c in GROUPS)
MISS = tuple(1 - x for x in SALE)


def offer(group, first, second):
    """Maximize conditional expected gain. Evaluate that same offer under the true law."""
    price, other, a, b, c = group
    x, y = first
    u, v = second
    left, right = a * (price - x), b * (other - u)
    one, two, both = left / (a + c), right / (b + c), (left + right) / (a + b + c)
    best = max(0.0, one, two, both)
    if best <= 1e-9:
        return 0.0, 0.0
    if best - one <= 1e-9:
        return one, a * (price - y) / (a + c)
    if best - two <= 1e-9:
        return two, b * (other - v) / (b + c)
    return both, (a * (price - y) + b * (other - v)) / (a + b + c)


@cache
def revenue(shares):
    """Optimize for estimated shares. Evaluate from full capacity for 30 dates."""
    require(min(shares) >= 0 and abs(sum(shares) - 1) < 1e-12, "shares")
    p, q, r = map(float, shares)
    a, b, c = map(float, SHARES)
    model = actual = [0.0] * len(STATES)
    for _ in range(30):
        plan, value = [], []
        for i, (ab, ac, bc) in enumerate(STATES):
            m, v = model[i], actual[i]
            # An unavailable product has infinite opportunity cost.
            closed = (math.inf, math.inf)
            short = (m - model[i - 36], v - actual[i - 36]) if ab else closed
            direct = (m - model[i - 6], v - actual[i - 6]) if ac else closed
            joint = (m - model[i - 37], v - actual[i - 37]) if ab and bc else closed
            x, u = offer(GROUPS[0], short, short)
            y, w = offer(GROUPS[1], direct, joint)
            z, t = offer(GROUPS[2], direct, joint)
            plan.append(m + p * x + q * y + r * z)
            value.append(v + a * u + b * w + c * t)
        model, actual = plan, value
    return actual[-1]


def triples(n):
    for i in range(n + 1):
        for j in range(n + 1 - i):
            yield i, j, n - i - j


def normalize(xs):
    total = sum(xs)
    return tuple(F(x, total) for x in xs) if total else (F(1, 3),) * 3


def corrected(counts):
    return normalize([x / p for x, p in zip(counts, SALE, strict=True)])


def posterior(counts, unsold):
    """Average the Dirichlet posterior means over the hidden no-sale counts."""
    totals = [F(0)] * 3
    for hidden in triples(unsold):
        mass = math.prod(
            math.comb(n + k, k) * r**k
            for n, k, r in zip(counts, hidden, MISS, strict=True)
        )
        for i in range(3):
            totals[i] += mass * (1 + counts[i] + hidden[i])
    return normalize(totals)


def likelihood(counts, unsold):
    """Constrained maximum likelihood with a possible boundary solution."""
    if not unsold:
        return normalize(counts)
    n = sum(counts) + unsold
    miss = tuple(map(float, MISS))

    def masses(z):
        return [
            x / n / (1 - z * r) if x else 0.0 for x, r in zip(counts, miss, strict=True)
        ]

    lo, hi = 0.0, 1 / max(miss)
    for _ in range(64):
        z = (lo + hi) / 2
        if z == lo or z == hi:
            break
        if sum(masses(z)) > 1:
            hi = z
        else:
            lo = z
    row = masses(lo)
    row[miss.index(max(miss))] += 1 - sum(row)
    return tuple(row)


def histories():
    """Five presentations of the full assortment cannot exhaust capacity earlier."""
    sale = tuple(p * q for p, q in zip(SHARES, SALE, strict=True))
    for unsold in range(6):
        for counts in triples(5 - unsold):
            mass = (
                F(math.factorial(5), math.factorial(unsold)) * (1 - sum(sale)) ** unsold
            )
            for n, p in zip(counts, sale, strict=True):
                mass *= p**n / math.factorial(n)
            yield counts, unsold, mass


def summary():
    require(signals() == (F(1, 5), F(1, 25), F(7, 25)), "counterexample")
    offset, prior, optimal = inventory()
    require(abs(offset - 58.5) < 1e-10, "offset")
    yield "task\trule\treturn\tgap\tloss_probability\tworst_delta"
    yield f"inventory\tuniform\t{prior:.6f}\t{optimal - prior:.6f}\t0.000000\t0.000000"
    yield f"inventory\toptimal\t{optimal:.6f}\t0.000000\t0.000000\t{optimal - prior:.6f}"
    sales = tuple(p * q for p, q in zip(SHARES, SALE, strict=True))
    require(corrected(sales) == SHARES, "population correction")
    base = revenue(normalize((1, 1, 1)))
    optimum = revenue(SHARES)
    rows = {
        "uniform": [(base, F(1))],
        "optimal": [(optimum, F(1))],
        "sales_limit": [(revenue(normalize(sales)), F(1))],
    }
    for counts, unsold, mass in histories():
        for rule, shares in (
            ("sales", normalize(counts)),
            ("adjusted", corrected(counts)),
            ("add_one", normalize([x + 1 for x in counts])),
            ("likelihood", likelihood(counts, unsold)),
            ("posterior", posterior(counts, unsold)),
        ):
            rows.setdefault(rule, []).append((revenue(shares), mass))
    for rule, cases in rows.items():
        require(sum(p for _, p in cases) == 1, "probability")
        require(max(v for v, _ in cases) <= optimum + 1e-7, "upper bound")
        value = math.fsum(v * float(p) for v, p in cases)
        losses = sum(p for v, p in cases if v < base - 1e-7)
        worst = min(v - base for v, _ in cases)
        yield f"airline\t{rule}\t{value:.6f}\t{optimum - value:.6f}\t{float(losses):.6f}\t{worst:.6f}"


if __name__ == "__main__":
    table = "\n".join(summary()) + "\n"
    require(table == (HERE / "returns.tsv").read_text(), "unexpected results")
    print(table, end="")
