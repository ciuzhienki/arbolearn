"""Feasible starting plans and search certificates for small mathematical cases."""

import sys
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "amortized"
SOURCE = "6368cd71ef558171868a50907ea3f6113c8355e9cf69299bbaa1e92322013d05"


def verify_dependencies():
    ledger = (BASE / "source.sha256").read_bytes()
    if sha256(ledger).hexdigest() != SOURCE:
        raise ValueError("wrong reference")
    records = {
        name: h for h, name in (line.split() for line in ledger.decode().splitlines())
    }
    for name in ("prices.py", "check.py", "worker.rs", "price.rs"):
        if sha256((BASE / name).read_bytes()).hexdigest() != records[name]:
            raise ValueError(name)


verify_dependencies()
sys.path.insert(0, str(BASE))
try:
    from check import exact, ordering, quote, trace
    from prices import UNIT, Plan, dot, suffix, take
finally:
    del sys.path[0]

RULES = ("Axis", "Warm", "Pass", "Density", "Joint", "Floor")


@dataclass(frozen=True)
class Witness:
    gain: int
    path: tuple[int, ...]

    def rank(self):
        return -self.gain, self.path


@dataclass(frozen=True)
class Frame:
    best: Witness
    upper: int
    pending: int
    counts: tuple[int, ...]


def offers(plan, rule, prices, j):
    """One proposed paid action per stage at most. Zero means leave the stage for repair."""
    stages = plan.stages
    if rule == "Warm":
        scores = [[UNIT * r - prices[j] * c[j] for r, c in row] for row in stages]
        return [
            (t, max(range(len(v)), key=v.__getitem__)) for t, v in enumerate(scores)
        ]
    if rule == "Density":

        def ratio(t, a):
            r, c = stages[t][a]
            return F(r, c[j])

        selected = [
            (t, max(range(1, len(row)), key=lambda a: ratio(t, a)))
            for t, row in enumerate(stages)
        ]
        return sorted(selected, key=lambda ta: -ratio(*ta))
    if rule != "Pass":
        raise ValueError(rule)
    # Favor large rewards or small total costs. This never uses a shadow price.
    scores = [[r if j == 0 else -sum(c) for r, c in row] for row in stages]
    ids = [max(range(1, len(v)), key=v.__getitem__) for v in scores]
    total = sum(scores[t][a] for t, a in enumerate(ids))
    return [(t, a) for t, a in enumerate(ids) if len(stages) * scores[t][a] >= total]


def fill(plan, order, choices):
    """Reserve proposed actions, then fill any idle slots in the usual greedy order."""
    left = plan.capacity
    path = [0] * len(order)
    gain = checks = 0

    def accept(t, a):
        nonlocal gain, left, checks
        checks += 1
        value, cost = plan.stages[t][a]
        after = take(left, cost)
        if min(after) < 0:
            return False
        gain += value
        left = after
        path[t] = a
        return True

    attempted = [0] * len(order)
    for t, a in choices:
        if a:
            attempted[t] = a
            accept(t, a)
    for t, options in enumerate(order):
        if not path[t]:
            for a in options:
                if a and a != attempted[t] and accept(t, a):
                    break
    return Witness(gain, tuple(path)), checks


def solution(plan):
    answer = exact(plan)
    code = answer.path
    path = []
    for _ in plan.stages:
        code, a = divmod(code, 3)
        path.append(a)
    return Witness(answer.gain, tuple(reversed(path)))


def prepare(plan, rule):
    if rule not in RULES or not plan.stages or len(plan.capacity) != 2:
        raise ValueError("domain")
    for row in plan.stages:
        if not (
            2 <= len(row) <= 3
            and row[0] == (0, (0, 0))
            and all(r > 0 and min(c) > 0 for r, c in row[1:])
        ):
            raise ValueError("menu")
    prices, _ = quote(plan, "Axis", 0)
    order, _, _, _ = ordering(plan)
    best = fill(plan, order, ())[0]
    quotes = [(0, 0), (prices[0], 0), (0, prices[1])]
    paid = 0
    if rule in ("Warm", "Pass", "Density"):
        for axis in range(2):
            challenger, work = fill(plan, order, offers(plan, rule, prices, axis))
            best = min(best, challenger, key=Witness.rank)
            paid += work
    elif rule == "Joint":
        quotes.append(quote(plan, "Iterate", 0)[0])
    elif rule == "Floor":
        best = solution(plan)
    return order, best, paid, quotes


def replay(plan: Plan, rule, stops=None):
    """Record the requested prefix limits or every pop on tiny trees."""
    order, best, paid, prices = prepare(plan, rule)
    bounds = [(p, suffix(plan, p)) for p in prices]

    def upper(node):
        path, left, gain = node
        return gain + min(v[len(path)] + dot(p, left) for p, v in bounds) // UNIT

    stack = [((), plan.capacity, 0)]
    rows = []
    entered = cuts = leaves = checks = failed = 0
    peak = 1
    while True:
        if stops is None or not stack or entered in stops:
            rows.append(
                Frame(
                    best,
                    max([best.gain, *map(upper, stack)]),
                    len(stack),
                    (entered, cuts, leaves, peak, checks, failed),
                )
            )
        if not stack:
            return paid, rows
        node = stack.pop()
        entered += 1
        path, left, gain = node
        t = len(path)
        if upper(node) < best.gain:
            cuts += 1
            continue
        if t == len(order):
            leaves += 1
            best = min(best, Witness(gain, path), key=Witness.rank)
            continue
        for a in reversed(order[t]):
            checks += 1
            reward, cost = plan.stages[t][a]
            next_left = take(left, cost)
            if min(next_left) >= 0:
                stack.append(((*path, a), next_left, gain + reward))
            else:
                failed += 1
        peak = max(peak, len(stack))


def axis_checkpoints(plan):
    return trace(plan, "Axis", 0)
