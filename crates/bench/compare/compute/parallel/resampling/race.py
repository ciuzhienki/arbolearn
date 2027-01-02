"""Integer parent selection. No input weight means or cumulative probabilities."""

from typing import NamedTuple


class Batch(NamedTuple):
    parents: tuple[int, ...]
    attempts: int
    rounds: int
    shuffled: int

    @property
    def draws(self):
        return 2 * self.attempts


class Incomplete(RuntimeError):
    """The round limit expired. Keep costs and report failure without a parent list."""

    def __init__(self, attempts, rounds, shuffled, pending):
        super().__init__(f"{pending} slots pending after {rounds} rounds")
        self.attempts, self.rounds = attempts, rounds
        self.draws, self.shuffled = 2 * attempts, shuffled
        self.pending = pending


def _draw(draw, limit):
    value = draw(limit)
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("invalid uniform draw")
    return value


def proposals(population, width, distinct, draw):
    """Use a fresh partial shuffle in a distinct round."""
    if not distinct:
        return tuple(_draw(draw, population) for _ in range(width))
    selected, swaps = [], {}
    for end in range(population, population - width, -1):
        index = _draw(draw, end)
        selected.append(swaps.get(index, index))
        swaps[index] = swaps.get(end - 1, end - 1)
    return tuple(selected)


def attempt(population, count, bound, estimate, draw, distinct):
    """Return one label or a rejection per unfinished slot."""
    result = []
    for label in proposals(population, count, distinct, draw):
        value = estimate(label)
        if type(value) is not int or not 0 <= value <= bound:
            raise ValueError("estimate outside the integer envelope")
        result.append(label if _draw(draw, bound) < value else None)
    return tuple(result)


def select(
    population, width, bound, estimate, draw, *, distinct_rounds=0, max_rounds=None
):
    """Require positive total mean or set max_rounds for an explicit failure exit.

    Every estimate(i) returns a fresh integer in [0, bound] for the frozen state.

    Every draw(n) returns an independent uniform integer in [0, n).

    Use independent proposals after distinct_rounds or shuffle forever with None.
    """
    if any(type(x) is not int or x < 1 for x in (population, width, bound)):
        raise ValueError("positive integer population, width, and bound required")
    if distinct_rounds is not None and (
        type(distinct_rounds) is not int or distinct_rounds < 0
    ):
        raise ValueError("invalid number of distinct rounds")
    if distinct_rounds != 0 and width > population:
        raise ValueError("too few labels for a distinct round")
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 0):
        raise ValueError("invalid round limit")
    parents = [-1] * width
    pending = list(range(width))
    attempts = rounds = shuffled = 0
    while pending:
        if rounds == max_rounds:
            raise Incomplete(attempts, rounds, shuffled, len(pending))
        distinct = distinct_rounds is None or rounds < distinct_rounds
        choices = attempt(population, len(pending), bound, estimate, draw, distinct)
        if distinct:
            shuffled += len(pending)
        rounds += 1
        attempts += len(pending)
        retry = []
        for slot, label in zip(pending, choices, strict=True):
            if label is not None:
                parents[slot] = label
            else:
                retry.append(slot)
        pending = retry
    return Batch(tuple(parents), attempts, rounds, shuffled)
