"""Small chance interfaces. A deployment law is never an argument to a planner."""

from collections import defaultdict
from collections.abc import Callable
from fractions import Fraction as F
from functools import cache
from math import comb, sqrt
from typing import NamedTuple

BANK = F(3, 4)
HALF = F(1, 2)
BUDGETS = (8, 32, 128, 512)
SIZES = (8, 16, 32, 128, 512)
RATES = (HALF, F(5, 8), BANK, F(7, 8), F(1))


def forecast(g, mass):
    """Explicit model of the two possible Go terminals in ordinary, loss order."""
    if not 0 <= mass <= 1:
        raise ValueError("invalid forecast")
    return ((1 - mass, g), (mass, g - 1))


def weighted(table, ordinary=True, loss=True):
    present = [
        (p, x)
        for (p, x), seen in zip(table, (ordinary, loss), strict=True)
        if seen and p
    ]
    if not present:
        raise ValueError("zero covered mass")
    return sum(p * x for p, x in present) / sum(p for p, _ in present)


def witness(g, draws):
    """A worst-case error lower bound and the matching clean-history Go probability."""
    clean = (1 - 2 * g) ** draws
    return clean / (1 + clean), 1 / (1 + clean)


class Adapter(NamedTuple):
    draws: int
    values: int
    lottery: int
    reads: int
    decide: Callable[[int], tuple[F | None, int | F]]


def adapter(method, g, n, table=None):
    """Compress a fixed batch of terminal observations to its loss count."""
    if n < 2 or not 0 < g < HALF:
        raise ValueError("invalid risk or budget")
    if (table is None) != (method in ("Cache", "Redraw", "Pair")):
        raise ValueError("wrong model interface")
    if method == "Pair":
        _, alpha = witness(g, n)
        return Adapter(n, n, 1, 0, lambda k: (None, alpha if not k else 0))
    if method in ("Cache", "Redraw"):
        m = 1 if method == "Cache" else n
        estimate = lambda k: g - F(k, m)
        reads = 0
        values = m
    elif method == "Covered":
        m = values = n
        reads = 1
        estimate = lambda k: weighted(table, k < n, k > 0)
    elif method in ("Complete", "Stale"):
        m = 0
        reads = 1
        values = sum(bool(p) for p, _ in table)
        estimate = lambda k: weighted(table)
    else:
        raise ValueError("unknown adapter")

    def choose(k):
        q = estimate(k)
        return q, int(q > 0)

    return Adapter(m, values, 0, reads, choose)


@cache
def counts(draws, rate):
    a, b = rate.numerator, rate.denominator
    weights = tuple(
        comb(draws, k) * a**k * (b - a) ** (draws - k) for k in range(draws + 1)
    )
    if sum(weights) != b**draws:
        raise ArithmeticError("lost binomial mass")
    return weights


def score(plan, g, rate):
    """Integrate the count law, then an independent real deployment."""
    weights = counts(plan.draws, rate)
    total = sum(weights)
    true = g - rate
    go = bias = mse = F(0)
    for k, w in enumerate(weights):
        if not w:
            continue
        estimate, prob = plan.decide(k)
        go += w * prob
        if estimate is not None:
            error = estimate - true
            bias += w * error
            mse += w * error**2
    go /= total
    wrong = go if true < 0 else 1 - go if true > 0 else F(0)
    return (
        go,
        go * true,
        wrong * abs(true),
        go * rate,
        wrong,
        bias / total if not plan.lottery else None,
        mse / total if not plan.lottery else None,
    )


def signal_table(accuracy):
    """Public predictive model. Columns are observation, bit, and joint probability."""
    accuracy = F(accuracy)
    if not HALF <= accuracy <= 1:
        raise ValueError("signal accuracy outside this family")
    return [
        (s, h, p / 2)
        for s in (0, 1)
        for h in (0, 1)
        if (p := accuracy if s == h else 1 - accuracy)
    ]


def continuation(gap, credits):
    """Test V > 3/4 with exact rationals. Only the displayed V uses square roots."""
    if credits == 0:
        expected = (1 + gap) / 2
        return expected, expected > BANK
    draws = credits - 1
    if draws < 2:
        raise ValueError("one guess lacks support")
    y = F(credits, 2 * draws)
    left = gap**2 - y**2
    choose = left > 0 and left**2 * draws > 4 * y * y
    value = (
        0.5
        + 0.5 * (sqrt(1 / draws + float(gap**2)) - 1 / sqrt(draws)) * draws / credits
    )
    return value, choose


class Plan(NamedTuple):
    groups: int
    predictions: int
    terminals: int
    credits: int
    value: float | F | None
    enter: int | None


def inspect(table, n, private):
    """Private is a nonimplementable diagnostic. It cannot return a secret action map."""
    groups = defaultdict(list)
    for s, h, w in table:
        groups[(s, h) if private else s].append((h, w))
    m = len(groups)
    if n % m:
        raise ValueError("unequal budgets")
    k = n // m
    if k and (k - 1) // 2 < max(map(len, groups.values())):
        return Plan(m, 0, 0, 0, None, None)
    gaps = set()
    for items in groups.values():
        mass = sum(w for _, w in items)
        pay = [sum(w for h, w in items if a == h) / mass for a in (0, 1)]
        gaps.add(abs(pay[1] - pay[0]))
    # Symmetry makes all backed-up values identical. Their weights sum to one.
    if len(gaps) != 1 or sum(x[2] for x in table) != 1:
        raise ValueError("requires the symmetric family")
    value, enter = continuation(gaps.pop(), k)
    return Plan(
        m,
        1 + m if n else 0,
        1 + 2 * len(table),
        2 * n - m if n else 0,
        value,
        int(enter),
    )


def deploy(enter, accuracy):
    """Even for the illegal planner the acting policy can only copy a public signal."""
    if enter is None:
        return (None,) * 4
    won = sum(p for s, h, p in signal_table(accuracy) if s == h)
    reward = won if enter else BANK
    return reward, max(BANK, accuracy) - reward, enter * (1 - won), 1 + enter
