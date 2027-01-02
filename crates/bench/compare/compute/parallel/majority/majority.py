"""Sample an equal-prior reverse KL root with one batch of independent signs."""

from fractions import Fraction as F


class Uniform:
    """Reveal a dyadic cell only as far as a comparison requires."""

    def __init__(self, rng):
        self.rng = rng
        self.num = 0
        self.denom = 1

    def refine(self):
        self.num = (self.num << 16) | self.rng.getrandbits(16)
        self.denom <<= 16

    def endpoints(self):
        return F(self.num, self.denom), F(self.num + 1, self.denom)


def active(t, rng):
    """Return a uniform conditional on falling below t/(1+sqrt(1+t²))."""
    t = F(t)
    u = Uniform(rng)
    while True:
        lo, hi = u.endpoints()
        if hi * (2 + t * hi) <= t:
            return u
        if lo * (2 + t * lo) >= t:
            return None
        u.refine()


def success(t, u, rng):
    t = F(t)
    v = Uniform(rng)
    while True:
        a, b = u.endpoints()
        c, d = v.endpoints()
        if d * (1 + t * b) ** 2 <= 1:
            return True
        if c * (1 + t * a) ** 2 >= 1:
            return False
        u.refine()
        v.refine()


def width(t, rng):
    """Choose the whole odd count, or zero, before observing any signs."""
    t = F(t)
    if t < 0:
        raise ValueError("expected a nonnegative scale")
    u = active(t, rng)
    if u is None:
        return 0
    n = 1
    while not success(t, u, rng):
        n += 2
    return n


def winner(signs, rng):
    """Return the majority sign. Zero width uses a fresh fair bit."""
    if not signs:
        return 2 * rng.getrandbits(1) - 1
    if len(signs) % 2 == 0 or any(s not in (-1, 1) for s in signs):
        raise ValueError("expected an odd number of signs")
    return 1 if sum(signs) > 0 else -1


def law(probs):
    """Integrate independent final sign coins with known probabilities."""
    if not probs:
        return F(1, 2)
    if len(probs) % 2 == 0:
        raise ValueError("expected odd count")
    dist = [F(1)]
    for p in probs:
        p = F(p)
        if not 0 <= p <= 1:
            raise ValueError("invalid sign probability")
        dist.append(F(0))
        for i in range(len(dist) - 1, 0, -1):
            dist[i] = (1 - p) * dist[i] + p * dist[i - 1]
        dist[0] *= 1 - p
    return sum(dist[len(dist) // 2 :])
