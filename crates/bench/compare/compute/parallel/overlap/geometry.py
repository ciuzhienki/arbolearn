"""Analytic scorer and integer reference for two actions. No input key required."""

from fractions import Fraction as F
from functools import cache
from itertools import product
from math import isqrt
from typing import NamedTuple

Q = 65536
D = 4 * Q * Q
VALUE = 24 * Q
DEN = D * VALUE
TICKS = 2**24
COSTS = (-2, -1, 0, 1, 2)  # units of 1/8
SETTINGS = tuple(product((-1, 1), (2, 3), (False, True)))
VARIANTS = tuple(product((0, 1), (-1, 1), (-1, 0, 1)))  # e is in halves


class Truth(NamedTuple):
    a: int
    b: int
    ga: int
    gb: int

    @property
    def gap(self):
        return self.a - self.b

    def margin(self, cost):
        return self.gap - cost * (DEN // 8)

    def avoidable(self, cost):
        # Difference in excess gate risk between choosing A and B.
        m = self.margin(cost)
        return min(self.ga - self.gb, 0) if m > 0 else max(self.ga - self.gb, 0)


def continuous(direction, tilt, edge):
    """Integrate the two hinges on the oriented coordinate under an affine law."""

    def right(k, slope):
        if k >= 1:
            return F()
        return (1 - k) ** 2 / 4 + slope * ((1 - k**3) / 3 - k * (1 - k**2) / 2) / 2

    def side(slope):
        value = F(0)
        for i in range(1, 25):
            value -= (right(F(16 + i, 32), slope) + right(F(i - 16, 32), -slope)) / 24
        start = F(28 if edge else -1, 32)
        end = start + F(1, 16)
        gate = (end - start) / 2 + slope * (end**2 - start**2) / 4
        return value - 2 * gate, gate

    x = F(direction * tilt, 4)
    va, ga = side(x)
    vb, gb = side(-x)
    return va, vb, ga, gb


@cache
def truth(direction, tilt, edge):
    """Return the exact discrete population in a common integer unit."""
    va = vb = ga = gb = 0
    for j in range(Q):
        z = 2 * j + 1 - Q
        dist = abs(direction * z - Q // 2)
        k = min(24, dist // (Q // 32))
        penalty = k * dist - (Q // 32) * k * (k + 1) // 2
        contact = direction * (
            z + min(dist, 10 * Q // 32) * (1 if direction * Q // 2 > z else -1)
        )
        gate = (18 if edge else 9) * Q // 32 <= contact < (20 if edge else 11) * Q // 32
        f = -penalty - 2 * VALUE * gate
        a, b = 4 * Q + tilt * z, 4 * Q - tilt * z
        va += a * f
        vb += b * f
        ga += a * gate * VALUE
        gb += b * gate * VALUE
    result = Truth(va, vb, ga, gb)
    ideal = continuous(direction, tilt, edge)
    for i, (raw, value) in enumerate(zip(result, ideal, strict=True)):
        bound = F(tilt, 12 * Q * Q) if i < 2 else F()
        if abs(F(raw, DEN) - value) > bound:
            raise ArithmeticError(
                (
                    "grid check failed",
                    direction,
                    tilt,
                    edge,
                    i,
                    F(raw, DEN),
                    value,
                    bound,
                )
            )
    return result


def limits():
    """Absolute bounds for one complete block and one development packet."""
    margins, gates = [], []
    packet = F()
    for scene in SETTINGS:
        table = truth(*scene)
        here = [abs(F(table.margin(c), DEN)) for c in COSTS]
        margins.extend(here)
        gates.extend(abs(F(table.avoidable(c), DEN)) for c in COSTS)
        packet = max(packet, sum(here) / len(here))
    n = len(margins)
    return (
        sum(margins) / n,
        F(sum(g >= F(1, 8) for g in margins), n),
        sum(gates) / n,
    ), packet


def sqrt_up(x):
    """Round a nonnegative rational square root up to a multiple of 1e-14."""
    den = 10**14
    a = isqrt(x.numerator * den**2 // x.denominator)
    return F(a + int(a * a * x.denominator != x.numerator * den**2), den)


def geometry():
    """Audit the full cost grid without observing any planner action."""
    limits_main, limit_dev = limits()
    cheap_loss = extra = near = near_severe = uncertain = 0
    print("direction tilt edge gap " + " ".join(str(F(c, 8)) for c in COSTS))
    for b, l, g in SETTINGS:
        model = truth(b, l, g)
        net = [model.margin(c) for c in COSTS]
        print(b, l, int(g), F(model.gap, DEN), *(f"{v / DEN:.9f}" for v in net))
        for c, m in zip(COSTS, net, strict=True):
            cheap_loss += max(0, m) - m * (c < 0)
            extra += (model.ga - model.gb) * (int(m > 0) - int(c < 0))
            near += abs(m) * 1024 <= DEN
            near_severe += abs(abs(m) - DEN // 8) * 1024 <= DEN
            uncertain += abs(m) * 6 * Q * Q <= DEN * l
    print("loss Cheap", F(cheap_loss, 40 * DEN))
    print("raw additional gate for exact vs Cheap", F(extra, 40 * DEN))
    print("near/severe boundary/sign uncertain (of 40)", near, near_severe, uncertain)
    print("bounds", limits_main, limit_dev)
    print("zero variance radii", *(float(v * 154 / (3 * 4095)) for v in limits_main))


if __name__ == "__main__":
    geometry()


@cache
def center_reference(direction, tilt, edge, sigma):
    """Reference moments under the mixture, excluding the common shift."""
    s2 = f1 = f2 = 0
    for k in range(Q):
        pos = direction * (2 * k + 1 - Q)
        dist = abs(pos - Q // 2)
        n = min(24, dist // (Q // 32))
        a = (28 if edge else -1) * (Q // 32)
        g = int(a <= pos < a + Q // 16)
        y = -n * dist + n * (n + 1) * (Q // 64) - 2 * g * VALUE
        variance = sigma * 7 * (1 + 4 * g) ** 2 * (VALUE // 32) ** 2
        d2 = (tilt * pos) ** 2
        s2 += d2
        f1 += d2 * y
        f2 += d2 * (y * y + variance)
    common = Q * (4 * Q) ** 2
    r = F(s2, common)
    c = F(f1, VALUE * s2)
    delta = F(truth(direction, tilt, edge).gap, DEN)
    best = F(f2, VALUE**2 * common) - r * c * c - (delta / 2) ** 2
    return c, best, r * (1 - r)
