"""Independent Bridge costs from first passages and renewal after falls."""

from itertools import accumulate
from math import fsum


def renewal(policy, hazard):
    """Count work per age of one attempt, without running a dispatcher."""
    horizon = 64
    reads, inside, checks, hits, jumps, falls, goals = (
        [0.0] * horizon for _ in range(7)
    )
    arrival = [1.0] + [0.0] * (horizon - 1)
    active = False
    for position, action in enumerate(policy):
        fast = active or action in "13"
        predict = (
            not active
            and action == "1"
            and policy[position + 1 : position + 2] in ("1", "3")
        )
        stay = 0.0 if fast else (2 / 3 if action == "0" else 1.0)
        fail = hazard if fast and position >= 15 else 0.0
        advance = 1 - stay - fail
        if stay:
            # A geometric number of stays can follow first arrival.
            for t in range(position + 1, horizon):
                arrival[t] += stay * arrival[t - 1]
        costs = inside if active else reads
        for t in range(position, horizon):
            mass = arrival[t]
            if not mass:
                continue
            costs[t] += mass
            falls[t] += mass * fail
            if position == 17:
                goals[t] += mass * advance
            if stay:
                hits[t] += mass * stay
                checks[t] += mass * (stay + advance * (position < 17))
            if predict:
                # Any fast transition that continues the run advances one.
                jumps[t] += mass * advance
        if not advance:
            break
        arrival = [0.0] + [mass * advance for mass in arrival[:-1]]
        active |= action == "3"

    # Convolve durations of failed attempts. Each reset starts a new attempt.
    delays = [(t + 1, p) for t, p in enumerate(falls) if p]
    starts = [1.0] + [0.0] * (horizon - 1)
    for t in range(1, horizon):
        starts[t] = fsum(p * starts[t - d] for d, p in delays if d <= t)
    weight = list(accumulate(starts))

    def total(series, end=horizon):
        return fsum(series[t] * weight[end - 1 - t] for t in range(end))

    original = total(reads)
    internal = total(inside)
    # Comparisons need a subsequent decision within the horizon.
    slow = total(checks, horizon - 1)
    repeat = original - total(hits, horizon - 1)
    extra = total(jumps, horizon - 1)
    return (
        -original - internal - 99 * total(falls),
        total(goals),
        original,
        repeat,
        repeat - extra,
        slow,
        slow + extra,
        internal,
    )
