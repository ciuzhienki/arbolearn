"""Two decisions with a uniform prior and a positive reverse KL penalty."""

from decimal import Decimal as D


def check(t):
    if not isinstance(t, D) or not t.is_finite() or t <= 0:
        raise ValueError("expected a finite positive decimal penalty")


def binary(first, second, t):
    """Return the raw value and the probability of the second action."""
    check(t)
    gap = second - first
    x = (1 + gap / (t + (t * t + gap * gap).sqrt())) / 2
    return first + x * gap, x


def mean(plus, n):
    if type(plus) is not int or type(n) is not int or n < 1 or not 0 <= plus <= n:
        raise ValueError("expected positive sample size and valid sign count")
    return D(2 * plus - n) / n


def fold(groups, safe, t):
    """Reduce (label mass, positive count, total count) once per label."""
    mass = 0
    total = D(0)
    children = []
    for weight, plus, n in groups:
        if type(weight) is not int or weight <= 0:
            raise ValueError("expected a positive integer mass")
        child = binary(D(0), mean(plus, n), t)
        children.append(child)
        total += weight * child[0]
        mass += weight
    if not mass:
        raise ValueError("empty label set")
    entry = total / mass
    return children, entry, binary(safe, entry, t)


def powers(plus, n):
    """Average products over ordered disjoint pairs of distinct observations."""
    mean(plus, n)
    w = D(1)
    for j in range(n // 2):
        w *= 4 * (plus - j) * (n - plus - j)
        w /= (n - 2 * j) * (n - 2 * j - 1)
        yield w


def corrected(plus, n, t):
    """Estimate a population value. Return the estimate and its bias bound."""
    check(t)
    mu = mean(plus, n)
    if n < 2:
        raise ValueError("need two fresh signs per label")
    c = (1 + t * t).sqrt()
    d = 1 / (c + t)
    terms = powers(plus, n)
    first = next(terms)
    value = mu + d * (1 - first)
    coefficient = 1 / (2 * c)
    tail = d - coefficient
    for j, w in enumerate(terms, start=2):
        coefficient *= (2 * j - 3) / (2 * j * (1 + t * t))
        value += coefficient * (first - w)
        tail -= coefficient
    if tail <= 0:
        raise ArithmeticError("increase precision to resolve the positive tail")
    bound = min(tail, d**3 / 4) / 4
    return value / 2 + bound, bound


def variance_bound(t, n, labels):
    """Independent conditional draws at every label of a fixed uniform table."""
    check(t)
    if type(n) is not int or n < 2 or type(labels) is not int or labels < 1:
        raise ValueError("expected at least one label and two signs")
    return (1 + 1 / t + 1 / (2 * t**3)) ** 2 / (4 * labels * n)


def matching(t):
    """Two laws on conditional sign means. Each pair lists mass then mean."""
    check(t)
    c = (1 + t * t).sqrt()
    u = (c + 3 * t) / (4 * (c + t))
    first = ((1 - u, D(0)), (u / 2, D(-1)), (u / 2, D(1)))
    second = ((D("0.5"), -u.sqrt()), (D("0.5"), u.sqrt()))
    return first, second
