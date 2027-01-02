"""Compose the root law with preplanned contests on bounded fixed scores."""

from fractions import Fraction as F

from majority import law, width, winner


def coin(p, rng):
    p = F(p)
    if not 0 <= p <= 1:
        raise ValueError("invalid coin probability")
    return rng.randrange(p.denominator) < p.numerator


def tree(prior, penalty, rng):
    """Visit the parent before the children in a binary contest. Leaves carry nonnegative IDs."""
    penalty = F(penalty)
    if penalty <= 1:
        raise ValueError("only the finite-mean case is implemented")
    slots = 1
    out = []
    while slots:
        if coin(penalty / (1 + penalty), rng):
            label = prior()
            if isinstance(label, bool) or not isinstance(label, int) or label < 0:
                raise ValueError("invalid label")
            out.append(label)
            slots -= 1
        else:
            out.append(-1)
            slots += 1
    return tuple(out)


def plan(t, penalty, prior, rng):
    if penalty <= 1:
        raise ValueError("only the finite-mean case is implemented")
    return tuple(tree(prior, penalty, rng) for _ in range(width(t, rng)))


def needs(forest):
    return tuple(sorted({i for tree in forest for i in tree if i >= 0}))


def score(tokens, rows, rng):
    """Draw a contest winner and return its deterministic score."""
    stack = []
    for i in reversed(tokens):
        if i >= 0:
            q = F(rows[i])
            if not 0 <= q <= 1:
                raise ValueError("score out of range")
            stack.append(q)
        else:
            left, right = stack.pop(), stack.pop()
            stack.append(left if coin((1 + left - right) / 2, rng) else right)
    if len(stack) != 1:
        raise ValueError("invalid tree")
    return stack[0]


def sample(t, penalty, prior, oracle, rng, teacher=False):
    """Compare entry to 1/2 with t = 1/(2λ) for root penalty λ.

    Use deterministic scores. With teacher=True, return the random conditional probability given the contest winners.
    """
    forest = plan(t, penalty, prior, rng)
    ids = needs(forest)
    rows = oracle(ids) if ids else {}
    qs = tuple(score(tokens, rows, rng) for tokens in forest)
    if teacher:
        return law(qs)
    return winner(tuple(2 * coin(q, rng) - 1 for q in qs), rng)
