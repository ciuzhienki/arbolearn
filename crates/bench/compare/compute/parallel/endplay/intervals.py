"""One-sided paired block bootstrap for the six blind endplay contrasts.

Call upper with the blind panel's play seed for each reference tree. Both calls start the same quality stream. Each replicate draws as many blocks as observed, uniformly with replacement. Throughput reuses the quality indices. Latency draws separately from the smaller panel of individual decisions.
"""

from fractions import Fraction
from hashlib import shake_256
from itertools import count, islice
from math import fsum, isfinite
from struct import iter_unpack

REPLICATES = 19_999
# ceil(B * (1 - 0.05 / 6)), counted from one.
RANK = REPLICATES - REPLICATES // 120


def _indices(seed, domain, n):
    """Use fixed groups of 4,096 big-endian words across Python versions."""
    limit = (1 << 32) // n * n
    for group in count():
        key = f"endplay/1/bootstrap/{seed}/{domain}/{group}".encode("ascii")
        words = shake_256(key).digest(4 * 4096)
        for (word,) in iter_unpack(">I", words):
            # Below the cutoff, each remainder occurs equally often.
            if word < limit:
                yield word % n


def _samples(seed, domain, n):
    indices = _indices(seed, domain, n)
    for _ in range(REPLICATES):
        yield tuple(islice(indices, n))


def _latencies(seed, times):
    # Sort small integer ranks per draw. Preserve the pair order when indexing and round only after averaging the middle ratios.
    ratios = [Fraction(a, b) for a, b in times]
    ordered = sorted(ratios)
    position = {value: i for i, value in enumerate(ordered)}
    ranks = [position[r] for r in ratios]
    n = len(times)
    for sample in _samples(seed, "latency", n):
        picked = sorted(map(ranks.__getitem__, sample))
        yield float((ordered[picked[(n - 1) // 2]] + ordered[picked[n // 2]]) / 2)


def _bound(values):
    return sorted(values)[RANK - 1]


def upper(
    seed: int,
    service: int,
    regret: list[float],
    severe: list[float],
    times: list[tuple[int, int]],
) -> tuple[float, float, float]:
    """Return upper bounds on excess regret, excess severe errors, and time ratio.

    Enter one candidate-minus-reference mean per 32-root block for each quality measure. Each time pair holds the candidate and reference sums over both timed passes in nanoseconds. The common factor of two cancels.
    """
    n = len(regret)
    if (
        type(seed) is not int
        or seed < 0
        or type(service) is not int
        or service not in (1, 32)
    ):
        raise ValueError("expected a nonnegative play seed and service 1 or 32")
    if not 0 < n <= 2**32 or n != len(severe):
        raise ValueError("expected paired quality blocks")
    if not all(map(isfinite, regret)) or not all(map(isfinite, severe)):
        raise ValueError("nonfinite quality differences")
    if not 0 < len(times) <= 2**32 or (service == 32 and len(times) != n):
        raise ValueError("missing or unpaired timing blocks")
    if any(
        len(pair) != 2 or any(type(x) is not int or x <= 0 for x in pair)
        for pair in times
    ):
        raise ValueError("expected positive integer timing pairs")

    candidate, reference = zip(*times)
    means, rates, ratios = [], [], []
    for sample in _samples(seed, "quality", n):
        means.append(fsum(map(regret.__getitem__, sample)) / n)
        rates.append(fsum(map(severe.__getitem__, sample)) / n)
        if service == 32:
            elapsed = sum(map(candidate.__getitem__, sample))
            baseline = sum(map(reference.__getitem__, sample))
            ratios.append(elapsed / baseline)
    return (
        _bound(means),
        _bound(rates),
        _bound(ratios if service == 32 else _latencies(seed, times)),
    )
