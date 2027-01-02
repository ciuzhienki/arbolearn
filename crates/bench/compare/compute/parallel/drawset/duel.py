"""One batch for exact scored reverse KL draws with a common interval."""

from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate
from typing import NamedTuple


class Tree(NamedTuple):
    """In the prefix, -1 splits and other integers name leaves. Empty means dense residual."""

    prefix: tuple[int, ...]
    holes: int


class Plan(NamedTuple):
    prior: tuple[int, ...]
    lo: F
    hi: F
    penalty: F
    trees: tuple[Tree, ...]
    needs: tuple[int, ...]


class Result(NamedTuple):
    winners: tuple[int, ...]
    scores: tuple[F, ...]
    dense_bits: int


def _exact(value):
    if type(value) not in (int, F):
        raise ValueError("expected an integer or fraction")
    return F(value)


def _coin(p, rng):
    if p == 0 or p == 1:
        return bool(p)
    return rng.randrange(p.denominator) < p.numerator


def plan(prior, lo, hi, penalty, k, rng, *, limit=None):
    """Choose the paid set before reading any score. Supply positive integer prior masses."""
    prior = tuple(prior)
    if not prior or any(type(p) is not int or p <= 0 for p in prior):
        raise ValueError("expected positive integer masses")
    lo, hi, penalty = map(_exact, (lo, hi, penalty))
    if hi < lo or penalty <= 0 or type(k) is not int or k <= 0:
        raise ValueError("invalid interval, penalty, or draw count")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("expected a positive position limit")
    n = len(prior)
    ends = tuple(accumulate(prior))

    def leaf():
        return bisect_right(ends, rng.randrange(ends[-1])) if n > 1 else 0

    if hi == lo or n == 1:
        trees = tuple(Tree((leaf(),), 0) for _ in range(k))
        return Plan(prior, lo, hi, penalty, trees, () if hi == lo else (0,))

    t = penalty / (hi - lo)
    u = max(t, 1 / t)
    stop = u / (1 + u)
    trees = []
    needs = set()
    for _ in range(k):
        if t < 1 and not _coin(t, rng):
            if len(needs) < n:
                needs.update(range(n))
            trees.append(Tree((), 0))
            continue
        prefix = []
        seen = set()
        holes = 1
        while holes and len(seen) < n and (limit is None or len(prefix) < limit):
            if _coin(stop, rng):
                i = leaf()
                seen.add(i)
                prefix.append(i)
                holes -= 1
            else:
                prefix.append(-1)
                holes += 1
        if len(needs) < n:
            needs.update(range(n) if holes else seen)
        trees.append(Tree(tuple(prefix), holes))
    return Plan(prior, lo, hi, penalty, tuple(trees), tuple(sorted(needs)))


def _posterior(prior, x, t):
    """Successive rational enclosures for each cumulative mass except the last."""
    total = sum(prior)
    weights = tuple(F(t * p, total) for p in prior)
    peak = max(x)
    low = peak + sum(w for w, v in zip(weights, x, strict=True) if v == peak)
    high = peak + t
    while True:
        lower = upper = F(0)
        row = []
        for w, v in zip(weights[:-1], x[:-1], strict=True):
            lower += w / (high - v)
            upper += w / (low - v)
            row.append((lower, upper))
        yield row
        middle = (low + high) / 2
        mass = sum(w / (middle - v) for w, v in zip(weights, x, strict=True))
        if mass >= 1:
            low = middle
        if mass <= 1:
            high = middle


def _bounds(prior, x, t, residual):
    if not residual:
        yield from _posterior(prior, x, t)
        return
    if not 0 < t < 1:
        raise ValueError("residual needs a penalty below the interval width")
    original = _posterior(prior, x, t)
    finite = _posterior(prior, x, 1 / t)
    for a, b in zip(original, finite, strict=True):
        yield [
            ((lo - t * end) / (1 - t), (hi - t * start) / (1 - t))
            for (lo, hi), (start, end) in zip(a, b, strict=True)
        ]


def _dense(prior, x, t, residual, rng):
    """Keep the same random prefix until its entire interval belongs to one label."""
    prefix, scale = 0, 1
    for bits, row in enumerate(_bounds(prior, x, t, residual)):
        low, high = F(prefix, scale), F(prefix + 1, scale)
        previous = F(0)
        for i, (left, right) in enumerate(row):
            if previous <= low and high <= left:
                return i, bits
            previous = right
        if previous <= low:
            return len(row), bits
        prefix = 2 * prefix + rng.randrange(2)
        scale *= 2
    raise ArithmeticError("missing cumulative bounds")


def _fold(tree, contest, fill):
    """Reverse the prefix with each parent before its children. Keep the suffix implicit."""
    stack = []
    holes = tree.holes

    def pop():
        nonlocal holes
        if stack:
            return stack.pop()
        if not holes:
            raise ValueError("missing child")
        holes -= 1
        return fill()

    for node in reversed(tree.prefix):
        if node == -1:
            left, right = pop(), pop()
            stack.append(contest(left, right))
        else:
            stack.append(node)
    if holes or len(stack) != 1:
        raise ValueError("incomplete tree")
    return stack[0]


def evaluate(plan, scores, rng):
    """Use a plan once, with one exact score per requested index and fresh random bits."""
    lo, hi = plan.lo, plan.hi
    answers = {i: _exact(scores[i]) for i in plan.needs}
    if any(q < lo or q > hi for q in answers.values()):
        raise ValueError("score outside the promised interval")
    if hi == lo:
        return Result(
            tuple(tree.prefix[0] for tree in plan.trees), (lo,) * len(plan.trees), 0
        )
    t = plan.penalty / (hi - lo)
    u = max(t, 1 / t)
    x = {i: (value - lo) / (hi - lo) for i, value in answers.items()}
    dense_bits = 0

    def draw(residual=False):
        nonlocal dense_bits
        full = tuple(x[i] for i in range(len(plan.prior)))
        i, bits = _dense(plan.prior, full, t if residual else u, residual, rng)
        dense_bits += bits
        return i

    def contest(i, j):
        return i if i == j or _coin((1 + x[i] - x[j]) / 2, rng) else j

    winners = tuple(
        _fold(tree, contest, draw) if tree.prefix else draw(True) for tree in plan.trees
    )
    return Result(winners, tuple(answers[i] for i in winners), dense_bits)
