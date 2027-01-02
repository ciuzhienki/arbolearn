"""Fixed-width ancestor proposals using public binary observations and integer masses."""

from bisect import bisect_right
from itertools import accumulate
from typing import NamedTuple

# A positive entry is the alert multiplier. A negative entry reserves quarters of the population for alerts.
METHODS = {
    "Direct": (0, 0, 0),
    "Flat": (1, 1, 1),
    "Late": (0, 0, 4),
    "Middle": (0, 4, 4),
    "Guided": (4, 4, 4),
    "Quarter": (-1, -1, -1),
    "Half": (-2, -2, -2),
    "Three": (-3, -3, -3),
    "Shrink": (2, 2, 2),
}


class Record(NamedTuple):
    failed_mass: int
    total_mass: int
    denominator: int
    mass_squares: int
    failures: int
    first: int
    second: int
    ancestors: int
    lost_alerts: int
    trials: int
    bits: int


class Draw:
    def __init__(self, random_bits):
        self.random_bits = random_bits
        self.trials = self.bits = 0

    def __call__(self, bound):
        if bound < 1:
            raise ValueError("empty proposal")
        if bound == 1:
            self.trials += 1
            return 0
        size = (bound - 1).bit_length()
        while True:
            self.trials += 1
            self.bits += size
            k = self.random_bits(size)
            if k < bound:
                return k


def choose(observed, mass, denominator, method, draw):
    """Return selected labels and exact absolute masses with one common denominator."""
    n = len(mass)
    if not n or denominator <= 0 or min(mass) <= 0 or not 0 <= observed < 1 << n:
        raise ValueError("support")
    if method > 0:
        b = (
            [1] * n
            if method == 1
            else [method if observed >> i & 1 else 1 for i in range(n)]
        )
        cdf = list(accumulate(m * b[i] for i, m in enumerate(mass)))
        total = cdf[-1]
        parents = [bisect_right(cdf, draw(total)) for _ in range(n)]
        out = [total * (method // b[i]) for i in parents]
        return parents, out, denominator * n * method

    if method not in (-1, -2, -3) or (n * method) % 4:
        raise ValueError("quota")
    # Within a stratum, the draw probability is the parent's share of the stratum mass.
    parents, out = [], []
    alerts = -method * n // 4
    for flag in (0, 1):
        ids = [i for i in range(n) if (observed >> i & 1) == flag]
        if not ids:
            continue
        k = n if len(ids) == n else (alerts if flag else n - alerts)
        cdf = list(accumulate(mass[i] for i in ids))
        parents.extend(ids[bisect_right(cdf, draw(cdf[-1]))] for _ in range(k))
        # k divides 3n for all three quotas.
        out.extend([cdf[-1] * (3 * n // k)] * k)
    return parents, out, denominator * 3 * n


def sample(width, method, advance, random_bits):
    """The simulator accepts a gather of parent indices and returns only an observation mask."""
    if width < 1:
        raise ValueError("width")
    draw = Draw(random_bits)
    labels = range(width)
    mass, denominator = [1] * width, width
    counts = []
    lost = 0
    observed = advance(None)
    for proposal in METHODS[method]:
        if not 0 <= observed < 1 << width:
            raise ValueError("observation mask")
        parents = None
        if proposal:
            parents, mass, denominator = choose(
                observed, mass, denominator, proposal, draw
            )
            lost += bool(observed) and not any(observed >> i & 1 for i in parents)
            labels = [labels[i] for i in parents]
        counts.append(len(set(labels)))
        observed = advance(parents)
    if not 0 <= observed < 1 << width:
        raise ValueError("terminal mask")
    failures = observed.bit_count()
    failed_mass = (
        failures
        if method == "Direct"
        else sum(v for i, v in enumerate(mass) if observed >> i & 1)
    )
    return Record(
        failed_mass,
        sum(mass),
        denominator,
        sum(m * m for m in mass),
        failures,
        *counts,
        lost,
        draw.trials,
        draw.bits,
    )
