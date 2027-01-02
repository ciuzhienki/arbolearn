"""An independent single-action check for the finite graph's outcome reduction."""

from math import isfinite

_SHIFT = 1074
_UNIT = 1 << _SHIFT


def _units(x):
    if type(x) not in (float, int):
        raise ValueError("expected a binary64 number")
    try:
        y = float(x)
    except OverflowError as error:
        raise ValueError("input outside binary64") from error
    if not isfinite(y):
        raise ValueError("expected a finite number")
    n, d = y.as_integer_ratio()
    return n << (_SHIFT + 1 - d.bit_length())


def score(rows, values):
    """Reduce raw (weight, reward, discount, successor) rows on known child values."""
    total = numerator = 0
    least = None
    for w, r, d, j in rows:
        if type(j) is not int or not 0 <= j < len(values):
            raise ValueError("invalid successor")
        weight, reward, discount, child = map(_units, (w, r, d, values[j]))
        if weight <= 0 or abs(discount) > _UNIT:
            raise ValueError("invalid weight or discount")
        least = weight if least is None else min(least, weight)
        total += weight
        numerator += weight * ((reward << _SHIFT) + discount * child)
    if least is None:
        raise ValueError("empty outcome row")
    # The smallest mass would round to zero, including the exact even tie.
    if least << (_SHIFT + 1) <= total:
        raise ArithmeticError("normalization erased a positive input weight")
    return numerator / (total << (2 * _SHIFT))
