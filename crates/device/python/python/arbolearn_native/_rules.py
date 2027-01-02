"""Common options for scalar root policies and tree targets."""

from numbers import Integral
from typing import TypedDict


class RootRule(TypedDict, total=False):
    """Options for one decision rule. Omit every field for greedy with uniform ties."""

    use_visits: bool
    epsilon: float
    temperature: float
    elite: int
    argmax: bool


def _options(width, use_visits, epsilon, temperature, elite, argmax, workers):
    if not isinstance(workers, Integral) or isinstance(workers, bool):
        raise TypeError("expected an integer worker count")
    if not 0 < workers < 2**32:
        raise ValueError("workers must be positive and fit in 32 bits")
    options = _rule(use_visits, epsilon, temperature, elite, argmax)
    if options[2] is not None and options[2] > width:
        raise ValueError("elite count exceeds the number of slots")
    return use_visits, options, int(workers)


def _rule(use_visits, epsilon, temperature, elite, argmax):
    if not isinstance(use_visits, bool):
        raise TypeError("use_visits must be a boolean")
    if not isinstance(argmax, bool):
        raise TypeError("argmax must be a boolean")
    if (
        use_visits + argmax + sum(x is not None for x in (epsilon, temperature, elite))
        > 1
    ):
        raise ValueError("choose one root weighting rule")
    if elite is not None:
        if not isinstance(elite, Integral) or isinstance(elite, bool):
            raise TypeError("expected an integer elite count")
        if elite < 1:
            raise ValueError("expected at least one elite")
        elite = int(elite)
    return epsilon, temperature, elite, argmax
