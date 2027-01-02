"""CPU reference for the ICML 2026 recursive MCTS algorithms 1–3 and 5–9."""

from dataclasses import dataclass, field
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from math import ceil, fsum, isfinite
from typing import NamedTuple


def _integer(x, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return x


def _number(x):
    if type(x) not in (float, int, Fraction) or (type(x) is float and not isfinite(x)):
        raise ValueError("expected a finite number")
    return Fraction(x)


def _weights(weights):
    w = tuple(map(_number, weights))
    if not any(w) or min(w) < 0:
        raise ValueError("weights must be nonnegative with positive total")
    return w


def assign(weights, draws, x):
    """Count points x+k in consecutive half-open intervals, exactly."""
    _integer(draws)
    x = _number(x)
    if not 0 <= x < 1:
        raise ValueError("offset outside [0,1)")
    w = _weights(weights)
    scale = draws / sum(w)
    prefix = -x
    previous = 0
    counts = []
    for mass in w:
        prefix += mass * scale
        end = ceil(prefix)
        counts.append(end - previous)
        previous = end
    return tuple(counts)


def _decimal(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def _constant(c):
    c = _number(c)
    if c <= 0:
        raise ValueError("exploration constant must be positive")
    return c


def _normalize(masses):
    total = sum(masses)
    policy = tuple(float(w / total) for w in masses)
    if any(w > 0 and p == 0 for w, p in zip(masses, policy)):
        raise ArithmeticError("positive action probability underflows binary64")
    return policy


def posterior(q, weights, draws, c):
    """Maximize E[Q] - c/sqrt(draws) KL(prior || policy) on visited actions."""
    _integer(draws, 1)
    c = _constant(c)
    q = tuple(map(_number, q))
    w = _weights(weights)
    if len(q) != len(w) or min(w) == 0:
        raise ValueError("each visited action needs a value and positive prior")
    best = max(q)
    if min(q) == best:
        return _normalize(w)
    with localcontext(Context(prec=60)) as context:
        total = sum(w)
        # Keep a tiny winner visible even when all other terms sum to nearly one.
        context.prec -= _decimal(min(w) / total).adjusted()
        p = tuple(_decimal(a / total) for a in w)
        penalty = _decimal(c) / Decimal(draws).sqrt()
        gap = tuple(_decimal(best - v) / penalty for v in q)
        # d = (u - max Q) / penalty. The best actions alone bound d below.
        lo = sum(a for a, g in zip(p, gap) if g == 0)
        hi = Decimal(1)
        for _ in range(96):
            if lo == hi:
                break
            d = (lo * hi).sqrt() if hi > 2 * lo else (lo + hi) / 2
            if sum(a / (d + g) for a, g in zip(p, gap)) > 1:
                lo = d
            else:
                hi = d
        raw = tuple(a / (hi + g) for a, g in zip(p, gap))
        mass = sum(raw)
        tolerance = Decimal("1e-20")
        if abs(mass - 1) > tolerance:
            raise ArithmeticError("posterior root failed to converge")
        # At the upper end of the root bracket these masses are lower bounds.
        # Renormalization alone can lift a tiny mass past the midpoint to zero.
        if min(raw) <= Decimal(2) ** -1075 * (1 + tolerance):
            raise ArithmeticError("cannot certify positive binary64 probabilities")
        return _normalize(raw)


class Result(NamedTuple):
    value: float
    policy: tuple[float, ...]
    counts: tuple[int, ...]
    q: tuple[float | None, ...]

    @property
    def action(self):
        """First maximum in action-index order. Terminal roots have no move."""
        return self.policy.index(max(self.policy)) if self.policy else None


@dataclass
class Cost:
    _batches: list[int] = field(default_factory=list)
    terminal_nodes: int = 0
    terminal_credits: int = 0
    unused: int = 0
    edges: int = 0
    max_depth: int = 0

    @property
    def batches(self):
        return tuple(self._batches)

    @property
    def rows(self):
        return sum(self._batches)

    @property
    def calls(self):
        return len(self._batches)


def _roots(roots, n, c, max_depth):
    _integer(n, 1)
    _constant(c)
    if max_depth is not None:
        _integer(max_depth)
    roots = tuple(roots)
    if not roots:
        raise ValueError("empty root batch")
    return roots


def _describe(describe, state, n, depth, cost):
    player, score, legal = describe(state)
    if type(player) is not int or player not in (-1, 1):
        raise ValueError("invalid active player")
    legal = tuple(map(_integer, legal))
    if len(set(legal)) != len(legal) or bool(legal) != (score is None):
        raise ValueError("invalid legal actions or terminal flag")
    cost.max_depth = max(cost.max_depth, depth)
    cost.edges += int(depth > 0)
    if score is not None:
        score = float(_number(score))
        cost.terminal_nodes += 1
        cost.terminal_credits += n
    return player, score, legal


def _predict(infer, states, cost):
    rows = tuple(infer(states))
    if len(rows) != len(states):
        raise ValueError("wrong inference batch length")
    cost._batches.append(len(rows))
    return rows


def _prior(row, legal):
    weights, value = row
    w = _weights(weights)
    if max(legal) >= len(w):
        raise ValueError("missing legal action weight")
    allowed = set(legal)
    masked = _weights(a if i in allowed else 0 for i, a in enumerate(w))
    return masked, float(_number(value))


def _backup(v0, weights, counts, q, c):
    draws = sum(counts)
    if draws == 0:
        return Result(v0, _normalize(weights), counts, tuple(q))
    hit = [a for a, k in enumerate(counts) if k]
    p = posterior([q[a] for a in hit], [weights[a] for a in hit], draws, c)
    policy = [0.0] * len(counts)
    for a, prob in zip(hit, p):
        policy[a] = prob
    expected = fsum(policy[a] * q[a] for a in hit)
    value = v0 / (draws + 1) + (draws / (draws + 1)) * expected
    return Result(value, tuple(policy), counts, tuple(q))


def recursive(roots, n, c, *, describe, step, infer, offset, max_depth=None):
    """Run one depth-first recursion per root, with singleton inference."""
    roots = _roots(roots, n, c, max_depth)
    cost = Cost()

    def visit(state, lane, path, budget):
        player, score, legal = _describe(describe, state, budget, len(path), cost)
        if score is not None:
            return player, Result(score, (), (), ())
        (row,) = _predict(infer, (state,), cost)
        w, v0 = _prior(row, legal)
        q = [None] * len(w)
        counts = (0,) * len(w)
        if budget > 1 and len(path) != max_depth:
            counts = assign(w, budget - 1, offset(lane, path))
            for a, k in enumerate(counts):
                if k:
                    other, child = visit(step(state, a), lane, path + (a,), k)
                    q[a] = child.value if other == player else -child.value
        else:
            cost.unused += budget - 1
        return player, _backup(v0, w, counts, q, c)

    return tuple(visit(s, i, (), n)[1] for i, s in enumerate(roots)), cost


@dataclass
class _Node:
    state: object
    lane: int
    path: tuple[int, ...]
    budget: int
    parent: int | None = None
    player: int = 0
    legal: tuple = ()
    weights: tuple = ()
    value: float | None = None
    counts: list = field(default_factory=list)
    q: list = field(default_factory=list)


def batched(
    roots, n, c, *, describe, step, infer, offset, max_depth=None, batch_size=None
):
    """Build a fixed cohort in levels, then propagate once in reverse row order."""
    roots = _roots(roots, n, c, max_depth)
    if batch_size is not None:
        _integer(batch_size, 1)
    cost = Cost()
    tree = [_Node(s, i, (), n) for i, s in enumerate(roots)]
    start = 0
    while start < len(tree):
        stop = len(tree)
        pending = []
        for i in range(start, stop):
            node = tree[i]
            node.player, node.value, node.legal = _describe(
                describe, node.state, node.budget, len(node.path), cost
            )
            if node.value is None:
                pending.append(i)
        width = batch_size or len(pending) or 1
        for j in range(0, len(pending), width):
            batch = pending[j : j + width]
            rows = _predict(infer, tuple(tree[i].state for i in batch), cost)
            for i, row in zip(batch, rows):
                node = tree[i]
                node.weights, node.value = _prior(row, node.legal)
                node.counts = [0] * len(node.weights)
                node.q = [None] * len(node.weights)
                if node.budget == 1 or len(node.path) == max_depth:
                    cost.unused += node.budget - 1
                    continue
                x = offset(node.lane, node.path)
                for a, k in enumerate(assign(node.weights, node.budget - 1, x)):
                    if k:
                        tree.append(
                            _Node(
                                step(node.state, a), node.lane, node.path + (a,), k, i
                            )
                        )
        start = stop

    results = []
    for node in reversed(tree):
        if node.legal:
            if len(node.path) != max_depth and sum(node.counts) != node.budget - 1:
                raise ArithmeticError("missing child credit")
            result = _backup(node.value, node.weights, tuple(node.counts), node.q, c)
        else:
            result = Result(node.value, (), (), ())
        if node.parent is None:
            results.append(result)
        else:
            parent = tree[node.parent]
            a = node.path[-1]
            parent.counts[a] = node.budget
            parent.q[a] = parent.player * node.player * result.value
    return tuple(reversed(results)), cost
