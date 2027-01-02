"""Integrate unknown list boundaries, including empty blocks and repeated stops."""

from dataclasses import dataclass
from fractions import Fraction as F

from terminal import complete


def zero(known):
    return dict.fromkeys((*known, None), F(0))


@dataclass
class Gap:
    inverse: F
    visible: F
    next: int | None
    accept: F

    def marked(self, stop):
        return self.visible if stop else self.visible * self.accept

    def emit(self, index, stop, hidden):
        return hidden.get(index, 0) * self.inverse + int(
            index == (None if stop else self.next)
        ) * self.marked(stop)

    def survive(self):
        return self.visible * (1 - self.accept)


def chance(base, hi, lo, counts, known, birth, scores):
    hidden = zero(known)
    for i in known:
        hidden[i] = counts[i] * (scores[i] - lo)
    inverse = F(1, base + sum(hidden.values()))
    accept = F(scores[birth] - lo, hi - lo) if birth is not None else F(0)
    return Gap(inverse, base * inverse, birth, accept), hidden


class Mass:
    """For m before x, track current m survival and completed m weighted by x survival."""

    def __init__(self, slots, weight=0):
        self.mass = self.alive = F(weight)
        self.total = zero(slots)
        self.previous = zero(slots)


def forward(
    c, lo, hi, k, initial, discover, m, x, bases, stop_weights, suffix, uniform
):
    nodes = (*initial, *discover)
    slots = (*nodes, None)
    matrix = {(i, j): F(0) for i in slots for j in slots}
    arrivals = [Mass(slots, int(n == 0)) for n in range(k)]
    mixed = []
    for r, base in enumerate(bases):
        final = r == len(discover)
        birth = None if final else discover[r]
        known = nodes[: len(initial) + r]
        first, hidden = chance(base, hi, lo, c, known, birth, m)
        second, _ = chance(base, hi, lo, c, known, birth, x)
        summed = zero(slots)
        after = [Mass(slots) for _ in range(k)]
        for n, row in enumerate(arrivals):
            rem = k - 1 - n
            if final:
                stop = F(1)
            elif rem == 0:
                stop = F(0)
            elif uniform:
                stop = F(rem, rem + len(discover) - r)
            else:
                stop = stop_weights[r] * suffix[r][rem - 1] / suffix[r][rem]
            for end, prob in [(True, stop), (False, 1 - stop)]:
                if not prob:
                    continue
                last = end and not rem
                dest = None if last else arrivals[n + 1] if end else after[n]
                if dest is not None:
                    dest.mass += prob * row.mass
                    dest.alive += prob * (
                        row.mass if end else row.alive * first.survive()
                    )
                for i in slots:
                    z = prob * row.previous[i]
                    summed[i] += z * second.inverse
                    matrix[i, None if end else birth] += z * second.marked(end)
                    if dest is not None:
                        value = prob * (
                            row.total[i] + row.alive * first.emit(i, end, hidden)
                        )
                        dest.total[i] += value
                        dest.previous[i] += value if end else z * second.survive()
        mixed.append(summed)
        arrivals = after

    # Hidden x emissions at gap r affect the whole discovered prefix at once.
    tail = zero(slots)
    for r in reversed(range(len(mixed))):
        for i in slots:
            tail[i] += mixed[r][i]
        for j in [discover[r - 1]] if r else initial:
            for i in slots:
                matrix[i, j] += tail[i] * c[j] * (x[j] - lo)
    return matrix


def gaps(total, c, lo, hi, k, initial, discover, m, x, *, uniform=False):
    base = total * hi - (hi - lo) * sum(c[i] for i in initial)
    bases = [base]
    probability = F(1)
    for i in discover:
        probability *= F((hi - lo) * c[i], base)
        base -= (hi - lo) * c[i]
        bases.append(base)
    weights = [F(total * lo, v) for v in bases]
    tail = complete(weights, k - 1)
    probability *= weights[-1] * tail[0][-1]
    args = (bases, weights, tail, uniform)
    a = forward(c, lo, hi, k, initial, discover, m, x, *args)
    b = forward(c, lo, hi, k, initial, discover, x, m, *args)
    return probability, {(i, j): v + b[j, i] for (i, j), v in a.items()}


def fill(matrix, slots, terminal, *, independent=False):
    _, one, both = terminal
    pairs = {}
    for i in slots:
        for j in slots:
            a, b = one.get(i, 0), one.get(j, 0)
            joint = a * b if independent else both.get((i, j), 0)
            pairs[i, j] = (
                matrix[i, j]
                + matrix[None, j] * a
                + matrix[i, None] * b
                + matrix[None, None] * joint
            )
    return pairs
