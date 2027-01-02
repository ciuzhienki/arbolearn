"""A signed logit correction and raw payoff from existing sparse draws.

The caller keeps the original drawset winners and scores. The correction
expects independent lists with one common lower to upper ratio. It consumes
only queried coordinates. Never use the result as a probability vector.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True, slots=True)
class Correction:
    signed: tuple[float, ...]
    payoff: float

    def gradient(self, student: Sequence[float]) -> tuple[float, ...]:
        """Differentiate cross-entropy in logits at a fixed student distribution."""
        if any(not 0 <= p <= 1 for p in student) or abs(fsum(student) - 1) > 1e-10:
            raise ValueError("expected student probabilities")
        return tuple(p - y for p, y in zip(student, self.signed, strict=True))


def coefficients(failure: Sequence[float]) -> list[float]:
    """Integrate all orders of a list, counting repeated tickets separately.

    E[t,k] is the mean product of k of the first t factors. Reverse the
    recursion for sum_k E[n,k]/k to obtain all exclusion integrals at once.
    Each update uses nonnegative terms. Time and space are quadratic.
    """
    if not failure or any(not 0 <= f <= 1 for f in failure):
        raise ValueError("expected a nonempty list of failure probabilities")
    if all(f == failure[0] for f in failure):
        # All occurrences have the same coefficient, even across distinct labels.
        total = 0.0
        for f in failure:
            total = 1.0 + f * total
        return [total / len(failure)] * len(failure)
    table = [[1.0]]
    for t, f in enumerate(failure, 1):
        prev = table[-1]
        row = [1.0]
        for k in range(1, t):
            row.append(((t - k) * prev[k] + k * f * prev[k - 1]) / t)
        row.append(f * prev[-1])
        table.append(row)
    n = len(failure)
    adjoint = [0.0] + [1 / k for k in range(1, n + 1)]
    result = [0.0] * n
    for t in range(n, 0, -1):
        prev, f = table[t - 1], failure[t - 1]
        result[t - 1] = fsum(k * adjoint[k] * prev[k - 1] for k in range(1, t + 1)) / t
        adjoint = [
            ((t - k) * adjoint[k] + (k + 1) * f * adjoint[k + 1]) / t for k in range(t)
        ]
    return result


def correct(
    prior: Sequence[int],
    low: int,
    high: int,
    lists: Sequence[Sequence[int]],
    answers: Mapping[int, tuple[int, float]],
) -> Correction:
    """Use raw multipliers and mover scores indexed by position in the prior.

    Draw with bounds prior[i]*low and prior[i]*high. Neither the score of a
    winner alone nor a set of unique draws suffices. Preserve each full list,
    including the last ticket. No access to unpaid scores is required.
    """
    if not prior or any(type(a) is not int or a <= 0 for a in prior):
        raise ValueError("expected a positive integer prior")
    if type(low) is not int or type(high) is not int or not 0 < low < high:
        raise ValueError("expected strict positive integer multiplier bounds")
    if len(lists) < 2 or not all(lists):
        raise ValueError("expected at least two nonempty independent lists")
    paid = {}
    for row in lists:
        for i in row:
            if type(i) is not int or not 0 <= i < len(prior):
                raise ValueError("invalid ticket")
            if i not in paid:
                m, q = answers[i]
                if type(m) is not int or not low <= m <= high or not isfinite(q):
                    raise ValueError("invalid multiplier or payoff")
                paid[i] = m / high, float(q), (high - m) / (high - low)

    out = [0.0] * len(prior)
    value = 0.0
    for held, row in enumerate(lists):
        known = sorted({i for k, other in enumerate(lists) if k != held for i in other})
        total = fsum(paid[i][0] for i in known)
        c = total / len(known)
        d = fsum(paid[i][0] * paid[i][1] for i in known) / total
        mass = [a * c for a in prior]
        scores = [d] * len(prior)
        for i in known:
            x, scores[i], _ = paid[i]
            mass[i] = prior[i] * x
        normalizer = fsum(mass)
        base = fsum(a * b for a, b in zip(mass, scores, strict=True)) / normalizer
        value += base
        scale = 1.0
        weights = coefficients([paid[i][2] for i in row])
        for i, a in zip(row, weights, strict=True):
            if i in known:
                continue
            x, q, _ = paid[i]
            delta = a * (x - c)
            out[i] += delta
            scale -= delta
            value += a * (x * (q - base) - c * (d - base))
        for i, v in enumerate(mass):
            out[i] += scale * (v / normalizer)
    return Correction(tuple(x / len(lists) for x in out), value / len(lists))
