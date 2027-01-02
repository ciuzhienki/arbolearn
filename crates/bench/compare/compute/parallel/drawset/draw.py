"""One nonadaptive batch for independent draws with their bounded integer weights.

Each call to randrange(stop) must return a fresh uniform integer in [0, stop).
The scores mapping contains actual integer weights, without normalization.
The caller keeps any original model scores separately.
"""

from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from typing import Protocol


class RandomSource(Protocol):
    def randrange(self, stop: int, /) -> int: ...


@dataclass(frozen=True, slots=True)
class Plan:
    """Immutable bounds, ordered lists including their last tickets, and paid set."""

    lo: tuple[int, ...]
    hi: tuple[int, ...]
    lists: tuple[tuple[int, ...], ...]
    needs: tuple[int, ...]

    @property
    def k(self) -> int:
        return len(self.lists)

    @property
    def tickets(self) -> int:
        return sum(map(len, self.lists))


@dataclass(frozen=True, slots=True)
class Result:
    """Each weights[j] is the exact integer weight of winners[j]."""

    winners: tuple[int, ...]
    weights: tuple[int, ...]
    teacher: dict[int, float]
    tickets: int


def plan(
    lo: Iterable[int],
    hi: Iterable[int],
    k: int,
    rng: RandomSource,
    *,
    hidden_scores: Iterable[bool] | None = None,
) -> Plan:
    """Select the entire query set before seeing any unknown weights.

    Mark hidden_scores[i] true if the caller needs a hidden model score even when the integer weight is fixed. Every ticket with unequal bounds needs its weight. If any bounds differ, list lengths have no deterministic cap.
    """
    lower, upper = tuple(lo), tuple(hi)
    if type(k) is not int or k < 1:
        raise ValueError("expected a positive integer draw count")
    if len(lower) != len(upper) or any(
        type(a) is not int or type(b) is not int or not 0 <= a <= b
        for a, b in zip(lower, upper, strict=True)
    ):
        raise ValueError("expected aligned nonnegative integer weight bounds")
    if not any(lower):
        raise ValueError("lower mass must be positive")
    hidden = None if hidden_scores is None else tuple(hidden_scores)
    if hidden is not None and (
        len(hidden) != len(lower) or any(type(flag) is not bool for flag in hidden)
    ):
        raise ValueError("expected one boolean per weight in hidden_scores")

    # A single integer chooses both the label and the lower/upper-only band.
    # Discard the position within its band so acceptance can be integrated out.
    ends = tuple(accumulate(upper))
    total = ends[-1]
    draw = rng.randrange
    needs = set()
    lists = []
    for _ in range(k):
        row = []
        while True:
            z = draw(total)
            i = bisect_right(ends, z)
            row.append(i)
            width = upper[i] - lower[i]
            if width or (hidden is not None and hidden[i]):
                needs.add(i)
            if z < ends[i] - width:
                break
        lists.append(tuple(row))
    return Plan(lower, upper, tuple(lists), tuple(sorted(needs)))


def _answers(p: Plan, scores: Mapping[int, int]) -> dict[int, int]:
    # Never iterate over a caller's mapping or read outside the batch.
    answers = {}
    for i in p.needs:
        w = scores[i]
        if type(w) is not int or not p.lo[i] <= w <= p.hi[i]:
            raise ValueError(f"invalid integer weight at index {i}")
        answers[i] = w
    return answers


def evaluate(plan: Plan, scores: Mapping[int, int], rng: RandomSource) -> Result:
    """Draw winners with exact weights and compute the conditional teacher.

    Supply one integer weight per index in plan.needs, including any fixed weights marked for score retrieval. Teacher entries can round to zero.
    Use a new plan for each independent packet. Replaying a plan fixes the ticket labels, so repeated calls share randomness even with fresh heights.
    """
    answers = _answers(plan, scores)
    draw = rng.randrange
    winners = []
    teacher: dict[int, float] = {}
    lo, hi = plan.lo, plan.hi
    for row in plan.lists:
        winner = None
        left = 1.0
        for i in row[:-1]:
            a = answers[i] - lo[i]
            d = hi[i] - lo[i]
            # Only the integer comparison selects a winner. Keep computing label contributions after a win, and sample even if left rounds to 0.
            if winner is None and draw(d) < a:
                winner = i
            mass = left * (a / d)
            if mass:
                teacher[i] = teacher.get(i, 0.0) + mass
            # Avoid subtracting a rounded probability near one from one.
            left *= (d - a) / d
        last = row[-1]
        if left:
            teacher[last] = teacher.get(last, 0.0) + left
        winners.append(last if winner is None else winner)
    k = plan.k
    return Result(
        tuple(winners),
        tuple(answers.get(i, lo[i]) for i in winners),
        {i: mean for i, x in teacher.items() if (mean := x / k)},
        plan.tickets,
    )


def teacher_exact(plan: Plan, scores: Mapping[int, int]) -> dict[int, Fraction]:
    """Small-case reference with exact fractions and no acceptance draws."""
    answers = _answers(plan, scores)
    teacher: dict[int, Fraction] = {}
    for row in plan.lists:
        remaining = Fraction(1, plan.k)
        for i in row[:-1]:
            h = Fraction(answers[i] - plan.lo[i], plan.hi[i] - plan.lo[i])
            mass = h * remaining
            if mass:
                teacher[i] = teacher.get(i, 0) + mass
            remaining -= mass
        if remaining:
            last = row[-1]
            teacher[last] = teacher.get(last, 0) + remaining
    return teacher
