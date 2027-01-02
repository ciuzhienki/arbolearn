"""One price vector per root. All branch bounds and comparisons use integers."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

UNIT = 256


def natural(x):
    return type(x) is int and x >= 0


@dataclass(frozen=True)
class Plan:
    capacity: tuple[int, ...]
    stages: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...]

    def __post_init__(self):
        d = len(self.capacity)
        if not d or not all(map(natural, self.capacity)):
            raise ValueError("capacity")
        for row in self.stages:
            if (0, (0,) * d) not in row:
                raise ValueError("missing idle option")
            for gain, cost in row:
                if not natural(gain) or len(cost) != d or not all(map(natural, cost)):
                    raise ValueError("option")


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def features(plan):
    """Three coefficients shared across resources. The feature scale includes UNIT."""
    reward = sum(max(r for r, _ in row) for row in plan.stages)
    total = [
        sum(max(cost[j] for _, cost in row) for row in plan.stages)
        for j in range(len(plan.capacity))
    ]
    gap = [
        F(max(0, m - b), max(1, m)) for m, b in zip(total, plan.capacity, strict=True)
    ]
    mass = sum(gap) or 1
    high, other = sorted([*gap, 0], reverse=True)[:2]
    rows = []
    for p, m in zip(gap, total, strict=True):
        scale = F(UNIT * reward, max(1, m))
        lead = max(0, p - (other if p == high else high))
        rows.append((scale * p, scale * p / mass, scale * lead))
    return tuple(rows)


def infer(rows, coefficients):
    """The three integer coefficients count quarters. Round ties to even."""
    if len(coefficients) != 3 or not all(map(natural, coefficients)):
        raise ValueError("coefficients")
    return tuple(round(dot(row, coefficients) / 4) for row in rows)


def suffix(plan, prices):
    if len(prices) != len(plan.capacity) or not all(map(natural, prices)):
        raise ValueError("prices")
    sums = [0] * (len(plan.stages) + 1)
    for t in reversed(range(len(plan.stages))):
        sums[t] = sums[t + 1] + max(
            UNIT * r - dot(prices, c) for r, c in plan.stages[t]
        )
    return sums


def dual(plan, prices):
    """Unrounded root bound in units of 1/256 of an integer gain."""
    return suffix(plan, prices)[0] + dot(plan.capacity, prices)


def fit(plans):
    """Minimize the mean normalized dual bound. No search or optimal labels."""
    data = [
        (plan, features(plan), max(1, dual(plan, (0,) * len(plan.capacity))))
        for plan in plans
    ]
    if not data:
        raise ValueError("empty fit")

    def loss(coef):
        return sum(F(dual(plan, infer(x, coef)), scale) for plan, x, scale in data)

    return min(product(range(9), repeat=3), key=loss)


@dataclass(frozen=True)
class Answer:
    reward: int
    actions: tuple[int, ...]
    upper: int
    entered: int
    cuts: int
    pending: int


def take(left, cost):
    return tuple(b - c for b, c in zip(left, cost, strict=True))


def search(plan, prices, budget=None):
    """Depth first with the same greedy incumbent and branch order for every price."""
    if budget is not None and not natural(budget):
        raise ValueError("budget")
    priced = suffix(plan, prices)
    free = suffix(plan, (0,) * len(plan.capacity))
    order = [sorted(range(len(row)), key=lambda a: -row[a][0]) for row in plan.stages]
    left, best, witness = plan.capacity, 0, ()
    for row, choices in zip(plan.stages, order, strict=True):
        for a in choices:
            reward, cost = row[a]
            after = take(left, cost)
            if min(after) >= 0:
                left, best, witness = after, best + reward, (*witness, a)
                break

    def upper(path, unused, earned):
        t = len(path)
        slack = min(free[t], priced[t] + dot(prices, unused))
        return earned + slack // UNIT

    stack = [((), plan.capacity, 0)]
    entered = cuts = 0
    while stack and (budget is None or entered < budget):
        path, left, gain = stack.pop()
        entered += 1
        t = len(path)
        if upper(path, left, gain) < best:
            cuts += 1
        elif t == len(order):
            if gain > best or (gain == best and path < witness):
                best, witness = gain, path
        else:
            for a in reversed(order[t]):
                reward, cost = plan.stages[t][a]
                after = take(left, cost)
                if min(after) >= 0:
                    stack.append(((*path, a), after, gain + reward))
    certificate = max(best, max((upper(*node) for node in stack), default=best))
    return Answer(best, witness, certificate, entered, cuts, len(stack))
