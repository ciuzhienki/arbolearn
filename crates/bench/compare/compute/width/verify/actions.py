"""Use only the frozen prefix for placement and fresh paired games for acceptance."""

from typing import NamedTuple

from jobs import require

CAPS = (64, 128, 256)
PLACEMENTS = ("full", "slots", "gap")
RULES = ("latest", "mean", "fixed", "sequential")


def allocate(tracks, name):
    require(len(tracks) == 8 and name in PLACEMENTS, "pool")
    slots = [i for i, t in enumerate(tracks) if not t.base.solved]
    if name == "gap":
        slots.sort(key=lambda i: (tracks[i].gap, i))
    return set(slots if name == "full" else slots[:4])


def sufficient(batch):
    """Compare the mixture to 160 with integer products over denominator 64."""
    if batch.net <= 0:
        return False
    value = 0
    for k in (1, 2, 4, 8):
        product = 1
        for j, n in enumerate(batch.counts):
            change = j % 3 - j // 3
            product *= (64 + k * (4 * change + 1)) ** n
        value += product
    return value >= (640 << (6 * batch.n))


class Pick(NamedTuple):
    switch: bool = False
    pairs: int = 0
    steps: int = 0
    ns: int = 0


def decide(run, extended, rule, cap):
    if not extended or not run.proposed:
        return Pick()
    if rule == "latest":
        return Pick(True)
    for batch in run.checks:
        if rule == "sequential" or batch.n == cap:
            approved = batch.net > 0 if rule == "mean" else sufficient(batch)
            if approved or batch.n == cap:
                return Pick(approved, batch.n, batch.steps, batch.ns)
    raise ValueError("missing paid cap")
