"""Plan a signed majority at a two-action root with an arbitrary positive prior."""

import sys
from fractions import Fraction as F
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# isort: split
from majority import Uniform


class Plan(NamedTuple):
    """The signed total of fixed votes and the count of independent oracle calls."""

    fixed: int
    calls: int

    def decide(self, votes):
        votes = tuple(votes)
        if len(votes) != self.calls or any(x not in (-1, 1) for x in votes):
            raise ValueError("expected one sign for each requested call")
        total = self.fixed + sum(votes)
        if total == 0:
            raise ValueError("tied plan")
        return 1 if total > 0 else -1


def _known(prior, gap, rng):
    """Invert the increasing derivative equation by exact comparisons against a draw."""
    coin = Uniform(rng)

    def inside(q):
        return gap * q * (1 - q) >= q - prior

    while True:
        lo, hi = coin.endpoints()
        if inside(hi):
            return Plan(1, 0)
        if not inside(lo):
            return Plan(-1, 0)
        coin.refine()


def _compare(s, c, shift, radius, event, rng):
    """Bound both sides of a coin test while retaining the same latent s."""
    u = Uniform(rng)
    u.refine()
    g = 1 - c * c
    while True:
        low, high = s.endpoints()
        left, right = sorted((c + low * shift, c + high * shift))
        amin = max(0, left, -right)
        amax = max(abs(left), abs(right))
        lo = amin + low * radius
        hi = amax + high * radius
        a, b = u.endpoints()
        if event == "active":
            yes = b * b * (g + lo * lo) <= lo * lo
            no = a * a * (g + hi * hi) >= hi * hi
        elif event == "stop":
            yes = b * (g + hi * hi) <= g
            no = a * (g + lo * lo) >= g
        elif event == "public":
            yes = b * hi <= amin
            no = a * lo >= amax
        else:
            raise ValueError(event)
        if yes:
            return -1 if event == "public" and right < 0 else 1
        if no:
            return 0
        s.refine()
        u.refine()


def plan(prior, shift, radius, rng):
    """Use gap / penalty = shift + radius * E[sign]. Request one batch, possibly empty."""
    prior, shift, radius = map(F, (prior, shift, radius))
    if not 0 < prior < 1 or radius < 0:
        raise ValueError("expected a full-support prior and nonnegative radius")
    if not radius:
        return _known(prior, shift, rng)
    s = Uniform(rng)
    s.refine()
    c = 2 * prior - 1

    def coin(event):
        return _compare(s, c, shift, radius, event, rng)

    if not coin("active"):
        return Plan(2 * rng.getrandbits(1) - 1, 0)
    n = 1
    while not coin("stop"):
        n += 2
    fixed = 0
    for _ in range(n):
        fixed += coin("public")
        if 2 * abs(fixed) > n:
            return Plan(1 if fixed > 0 else -1, 0)
    return Plan(fixed, n - abs(fixed))
