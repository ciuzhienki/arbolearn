"""Build a single packet without accessing values, then reduce it in proposal order."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Attempt:
    action: object
    count: int


@dataclass(frozen=True)
class Packet:
    attempts: tuple[Attempt, ...]
    capacity: int

    def rows(self):
        for trial in self.attempts:
            for _ in range(trial.count):
                yield trial.action


def _count(k):
    if type(k) is not int or k < 0:
        raise ValueError("expected a nonnegative integer")


def _unit(x):
    if not 0 <= x <= 1:
        raise ValueError("return outside [0, 1]")
    return x


def prepare(propose, length, capacity):
    """The first length that does not fit ends the packet. Zero ends it with success."""
    _count(capacity)
    left = capacity
    attempts = []
    while True:
        k = length()
        _count(k)
        if k > left:
            break
        attempts.append(Attempt(propose(), k))
        left -= k
        if not k:
            break
    return Packet(tuple(attempts), capacity)


def reduce_packet(packet, returns):
    """Sparse masses plus a coefficient on the prior. Repeated actions can remain separate."""
    _count(packet.capacity)
    it = iter(returns)
    end = object()
    remaining = packet.capacity
    answer = []
    reach = 1
    for index, trial in enumerate(packet.attempts):
        _count(trial.count)
        remaining -= trial.count
        if remaining < 0 or (not trial.count and index + 1 < len(packet.attempts)):
            raise ValueError("bad packet")
        accept = 1
        for _ in range(trial.count):
            value = next(it, end)
            if value is end:
                raise ValueError("missing return")
            accept *= _unit(value)
        answer.append((trial.action, reach * accept))
        reach *= 1 - accept
    if next(it, end) is not end:
        raise ValueError("extra return")
    return tuple(answer), reach


def sample_target(answer, propose, ticket):
    """Sample after the parallel reduction. Use fresh randomness for the fallback."""
    if not 0 <= ticket < 1:
        raise ValueError("ticket outside [0, 1)")
    entries, prior = answer
    last = None
    for action, weight in entries:
        if ticket < weight:
            return action
        ticket -= weight
        if weight:
            last = action
    if prior > 0:
        return propose()
    # Rounding can put the final ticket just past the last cumulative mass.
    return last


def length_sampler(rate, rng):
    """Poisson length via unit-rate arrival times. Intended for moderate rates."""
    if not math.isfinite(rate) or not 0 <= rate <= 32:
        raise ValueError("use a finite rate in [0, 32] for this reference")

    def draw():
        left = rate
        k = 0
        while left > 0:
            left += math.log1p(-rng.random())
            if left <= 0:
                break
            k += 1
        return k

    return draw


def sequential(propose, length, score, ticket, capacity):
    """Recycle unused rows on the first failure. Count every requested prediction."""
    _count(capacity)
    calls = 0
    while True:
        k = length()
        _count(k)
        if k and calls == capacity:
            return propose(), calls, True
        action = propose()
        for _ in range(k):
            if calls == capacity:
                return propose(), calls, True
            value = _unit(score(action))
            calls += 1
            u = ticket()
            if not 0 <= u < 1:
                raise ValueError("ticket outside [0, 1)")
            if u >= value:
                break
        else:
            return action, calls, False
