"""Offline finite-population moments. The planner does not import this module."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import pairwise, product
from typing import NamedTuple


class Moments(NamedTuple):
    variance: Q
    mass_variance: Q
    covariance: Q


def kernel(active, lag, retention, accuracy):
    """Law before the next proposal, or the terminal label if accuracy is absent."""
    active_chance = active * retention**lag
    result = {}
    for latent, mass in enumerate((1 - active_chance, active_chance)):
        if not mass:
            continue
        if accuracy is None:
            result[latent, 0] = mass
        else:
            if accuracy:
                result[latent, latent] = mass * accuracy
            if accuracy < 1:
                result[latent, 1 - latent] = mass * (1 - accuracy)
    return result


def second(width, retention, accuracy, gain, checkpoints, horizon):
    """Propagate the expected tensor square of the absolute empirical measure.

    Use no checkpoints for Direct, three with unit gain for Flat, and a single checkpoint at step 24 for Late.
    """
    if width < 1 or gain <= 0 or not 0 <= retention <= 1 or not 0 <= accuracy <= 1:
        raise ValueError("invalid parameters")
    grid = (0, *checkpoints, horizon)
    same = Q(1, width)
    # A deterministic starting point makes an initial identity selection exact.
    pairs = {((1, 0), (1, 0)): Q(1)}
    for before, after in pairwise(grid):
        if after <= before:
            raise ValueError("checkpoints must be inside the horizon and increasing")
        transition = [
            kernel(x, after - before, retention, accuracy if after < horizon else None)
            for x in range(2)
        ]
        nxt = defaultdict(int)
        for (x, y), weight in pairs.items():
            kx, ky = transition[x[0]], transition[y[0]]
            for (u, p), (v, q) in product(kx.items(), ky.items()):
                nxt[u, v] += (1 - same) * weight * p * q
            factor = Q(gain if x[1] else 1, gain if y[1] else 1)
            for v, p in ky.items():
                nxt[v, v] += same * weight * factor * p
        pairs = dict(nxt)
    failed = (1, 0)
    p = retention**horizon
    return Moments(
        pairs.get((failed, failed), 0) - p**2,
        sum(pairs.values()) - 1,
        sum(v for (x, _), v in pairs.items() if x == failed) - p,
    )


def example(high, low, gain):
    """Two fixed parents. Integrate selection, two independent payouts, and action."""
    choice = (Q(gain, gain + 1), Q(1, gain + 1))
    risks = (high, low)
    truth = (high + low) / 2
    score = mse = ratio = accept = Q(0)
    for a, b, x, y in product(range(2), repeat=4):
        pa = risks[a] if x else 1 - risks[a]
        pb = risks[b] if y else 1 - risks[b]
        probability = choice[a] * choice[b] * pa * pb
        wa, wb = 1 / (4 * choice[a]), 1 / (4 * choice[b])
        estimate = x * wa + y * wb
        score += probability * estimate
        mse += probability * (estimate - truth) ** 2
        ratio += probability * estimate / (wa + wb)
        accept += probability * (64 * estimate < 1)
    direct = (high * (1 - high) + low * (1 - low)) / 4
    return score, mse, ratio, direct, accept


def reduced(width, retention, accuracy, gain, checkpoints, horizon):
    """Independent three-moment recurrence for the absorbing hidden state."""
    accuracy = Q(accuracy)
    m = Q(1, width)
    r = 1 - m
    risk = retention**horizon
    if not checkpoints:
        return m * risk * (1 - risk), Q(0)
    inverse = 1 - accuracy + accuracy / gain
    active = (1 - accuracy + accuracy * gain) * inverse
    quiet = (accuracy + (1 - accuracy) * gain) * inverse
    u, v, d = m + r * retention ** checkpoints[0], Q(1), m
    for t, end in pairwise((*checkpoints, horizon)):
        j = d + active * (u - d) + quiet * (v - u)
        d = m * j
        u = r * retention ** (end - t) * u + d
        v = r * v + d
    return risk * (u - risk), risk * (v - 1)
