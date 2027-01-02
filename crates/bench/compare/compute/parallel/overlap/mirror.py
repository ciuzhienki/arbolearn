"""Exact ceiling from complementary residual strata before taking any samples."""

from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import accumulate

from geometry import COSTS, DEN, SETTINGS, VALUE, D, Q, limits, truth


@cache
def strata():
    """Count ranks separately, including the one split bin."""
    low, high = Counter(), Counter()
    for j in range(Q // 2, Q):
        z = 2 * j + 1 - Q

        def loss(x):
            k = min(24, abs(x - Q // 2) // (Q // 32))
            return k * abs(x - Q // 2) - k * (k + 1) * (Q // 64)

        raw = loss(-z) - loss(z)
        gate = int(28 * (Q // 32) <= z < 30 * (Q // 32))
        l = 16 * (j - Q // 2) ** 2
        h = 16 * (j + 1 - Q // 2) ** 2
        if l < D // 2:
            if gate:
                raise ArithmeticError("unexpected gate in first stratum")
            low[raw] += min(h, D // 2) - l
        if h > D // 2:
            high[raw, gate] += h - max(l, D // 2)
    if sum(low.values()) != D // 2 or sum(high.values()) != D // 2:
        raise ArithmeticError("invalid stratum masses")
    return low, high


@cache
def first(b, l):
    rows = sorted((b * l * score, p) for score, p in strata()[0].items())
    return tuple(x[0] for x in rows), tuple(accumulate((x[1] for x in rows), initial=0))


@cache
def losses(scene):
    """Packet loss histogram, in units of 1/(10 DEN), with both shock scales."""
    b, l, edge = scene
    table = truth(*scene)
    x, mass = first(b, l)
    out = Counter()
    base = sum(max(table.margin(c), 0) for c in COSTS)
    for (value, hit), w in strata()[1].items():
        g = hit * edge
        y = b * l * (value - 2 * g * VALUE)
        for shock, prob in ((1, 7), (-7, 1)) if g else ((0, 8),):
            # At x equal to the cutoff the decision remains B.
            costs = sorted(
                (2 * c * VALUE - y - offset, table.margin(c))
                for c in COSTS
                for offset in (0, b * l * shock * (VALUE // 8))
            )
            total = 2 * base
            previous = 0
            for cut, delta in costs:
                upper = mass[bisect_right(x, cut)]
                if upper > previous:
                    out[total] += (upper - previous) * w * prob
                total -= delta
                previous = upper
            if previous < D // 2:
                out[total] += (D // 2 - previous) * w * prob
    if sum(out.values()) != 8 * (D // 2) ** 2 or min(out) < 0:
        raise ArithmeticError("invalid loss histogram")
    return {F(k, 10 * DEN): F(p, 8 * (D // 2) ** 2) for k, p in out.items()}


def moments(scene):
    law = losses(scene)
    mean = sum(v * p for v, p in law.items())
    var = sum((v - mean) ** 2 * p for v, p in law.items())
    return mean, var, max(law)


def ceiling():
    metrics = [moments(scene) for scene in SETTINGS]
    n = len(SETTINGS)
    mean = sum(r[0] for r in metrics) / n
    var = sum(r[1] for r in metrics) / (n * n)
    bound = max(r[2] - r[0] for r in metrics) / n
    minimum = F(1, 200) + 154 * limits()[0][0] / (3 * 4095)
    return mean, var, bound, minimum


def left_mass(cutoff):
    """Truncated exact convolution. All individual losses are nonnegative."""
    states = {F(0): F(1)}
    for scene in SETTINGS:
        aggregate = Counter()
        for loss, p in losses(scene).items():
            for previous, weight in states.items():
                if loss + previous <= cutoff * len(SETTINGS):
                    aggregate[loss + previous] += p * weight
        states = aggregate
    return sum(states.values())


@cache
def power():
    """Verify the joint necessary condition for every proposed active candidate."""
    n = 4096
    mu, var, m, border = ceiling()
    cutoff = F(1, 256)
    p = left_mass(cutoff)
    share = F(3, 10)
    slope = F(47, 1000)
    required = F(791, 100000)
    eps = required - mu
    exact = (border - slope * cutoff) / (1 - slope)
    if not (
        p > share
        and slope**2 <= 22 * share / ((n - 1) * (1 - share))
        and cutoff < border < required < exact
        and eps > 0
    ):
        raise ArithmeticError("invalid necessary condition")
    left = 2 * n * (p - share) ** 2
    right = n * eps**2 / (2 * (var + m * eps / 3))
    if left <= 20 or right <= 11:
        raise ArithmeticError("power certificate failed")
    return {
        "mean_loss": str(mu),
        "variance": str(var),
        "max_packet_excess_over_eight": str(m),
        "zero_variance_threshold": str(border),
        "small_loss_probability": str(p),
        "necessary_mean_on_count_event": str(required),
        "exponents": [str(left), str(right)],
        "joint_power_upper": "17/1000000",
        "loss_by_scene": [{"scene": s, "mean": str(moments(s)[0])} for s in SETTINGS],
    }


if __name__ == "__main__":
    for scene in SETTINGS:
        print(scene, *map(float, moments(scene)))
    for k, v in power().items():
        if k == "exponents":
            print(k, *(float(F(x)) for x in v))
        elif k != "loss_by_scene":
            print(k, v, float(F(v)))
