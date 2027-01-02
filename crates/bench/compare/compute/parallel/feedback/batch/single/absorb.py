"""Independent ticket laws. No geometric gap formula or compressed gradient is used."""

from collections import defaultdict
from fractions import Fraction as F
from functools import cache


def outcomes(p, s, m, x, *, marked):
    """The trial draws from the student first. Then it starts a new teacher list."""
    v = 1 - s

    @cache
    def visit(order, a, b):
        stop = defaultdict(F)
        pending = defaultdict(F)
        # In the marked experiment termination starts only after the student accepted.
        if not marked or a is not None:
            stop[order, a, order[0] if b is None else b] += s
        for i, prob in enumerate(p):
            record = order if i in order else order + (i,)
            if marked and a is None:
                pending[record, None, None] += prob * (1 - m[i])
                pending[record, i, None] += prob * m[i]
            elif marked and b is None:
                pending[record, a, None] += prob * (1 - x[i])
                pending[record, a, i] += prob * (x[i] - s)
            else:
                pending[record, a, b] += prob * v
        stay = pending.pop((order, a, b), 0)
        for target, weight in pending.items():
            if weight:
                for state, mass in visit(*target).items():
                    stop[state] += weight * mass
        return {state: value / (1 - stay) for state, value in stop.items()}

    result = {}
    for z, mass in enumerate(p):
        for state, a in visit((z,), None, None).items():
            result[state] = mass * a
    visit.cache_clear()
    return result


def raw(p, s, m, x, u, pi):
    """Couple suffix draws by sharing the teacher coins on overlapping suffixes.

    Condition the whole gradient on the teacher result. Resolve the affine
    recurrence by eliminating the self-loop. The second moment then needs
    just a single further self-loop, for the squared surviving coefficient.
    """
    v = 1 - s
    labels = range(len(p))
    delta = [a - b for a, b in zip(u, pi, strict=True)]
    z = sum(p[j] * x[j] for j in labels)
    a = v - sum(p[i] * (1 - m[i]) ** 2 for i in labels)
    b = v - sum(p[i] * (1 - m[i]) * (1 - x[i]) for i in labels)
    h = {}
    norm = F(0)
    for i in labels:
        for j in labels:
            ij, ji = m[i] * x[j], m[j] * x[i]
            value = (ij - ji) / (ij + ji)
            h[i, j] = value
            norm += 2 * u[i] * pi[j] * value**2
    means = []
    for j in labels:
        weight = z * (1 - s / x[j])
        mean = [weight * (1 - m[j]) * value for value in delta]
        for i in labels:
            flow = weight * m[j] * pi[i] * h[j, i] - p[i] * (1 - x[i]) * m[i] * h[i, j]
            mean[j] += flow
            mean[i] -= flow
        means.append([y / b for y in mean])
    if [sum(pi[j] * means[j][i] for j in labels) for i in labels] != delta:
        raise ValueError("teacher-conditioned mean")
    moment = F(0)
    for i in labels:
        for j in labels:
            w = h[i, j]
            marked = means[j][i] - means[j][j]
            moment += 2 * p[i] * pi[j] * m[i] * w * (m[i] * w + (1 - m[i]) * marked)
    return moment / a, norm
