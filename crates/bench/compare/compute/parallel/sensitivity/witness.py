"""Independent high precision mass solve and the three-action example."""

from decimal import Decimal as D
from decimal import localcontext
from itertools import permutations, product


def solve(scores, priors, penalty):
    """Bisect strictly above the top score with caller-selected Decimal precision."""

    def posterior(z):
        return tuple(p * penalty / (z - q) for p, q in zip(priors, scores, strict=True))

    lo = max(scores)
    hi = lo + penalty
    while True:
        z = (lo + hi) / 2
        if z == lo or z == hi:
            break
        if sum(posterior(z)) > 1:
            lo = z
        else:
            hi = z
    pi = posterior(hi)
    raw = sum(p * q for p, q in zip(pi, scores, strict=True))
    w = tuple(m * m / p for m, p in zip(pi, priors, strict=True))
    return raw, pi, tuple(x / sum(w) for x in w)


def three():
    with localcontext() as ctx:
        ctx.prec = 40
        means = (D("0.5"), D(1), D(0))
        prior = (D("0.25"), D("0.5"), D("0.25"))
        t = D("0.5")
        truth = solve(means, prior, t)[0]
        totals = {}
        for name in ("Slope", "Even"):
            paid = [D(0)] * 3
            error = 0
            for order in permutations(range(3)):
                for x, y in product((0, 1), repeat=2):
                    row = [D(x), D(1), D(0)]
                    slope = solve(row, prior, t)[2]
                    arm = (
                        max(order, key=slope.__getitem__)
                        if name == "Slope"
                        else order[0]
                    )
                    prob = (means[arm] if y else 1 - means[arm]) / 12
                    row[arm] = (row[arm] + y) / 2
                    answer = solve(row, prior, t)[0]
                    error += prob * (truth - answer) ** 2
                    paid[arm] += prob
            totals[name] = error, paid
        return totals
