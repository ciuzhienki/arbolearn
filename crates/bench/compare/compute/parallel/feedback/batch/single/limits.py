"""Certify counterexamples by exact absorption and a two-sided rational KL."""
# usage: python3 -BS limits.py

import sys
from decimal import Decimal, localcontext
from fractions import Fraction as F

from audit import work
from one_check import check, normalized
from set_limits import log_range


def rare(s, eps, delta, extra=0):
    if extra:
        p = (eps, 1 - eps - extra, extra)
    else:
        p = (eps, 1 - eps)
    t = s / (1 - delta)
    return p, s, (F(1),) + (t,) * (len(p) - 1), (1 - delta,) + (t,) * (len(p) - 1)


def bounds(case, risk):
    p, s, m, x = case
    pi, u = normalized(p, x), normalized(p, m)
    low = high = 0
    for a, b in zip(pi, u, strict=True):
        lo, hi = log_range(a / b)
        low += a * lo
        high += a * hi
    check(high >= low > 0, "uncertified divergence")
    return (1 - s * s) * risk / (4 * high), (1 - s * s) * risk / (4 * low)


def decimal_bounds(interval, digits=12):
    lo, hi = interval
    whole = 10**digits
    a = lo * whole // 1
    b = -(-hi * whole // 1)
    with localcontext() as ctx:
        ctx.prec = digits + 6
        return str(Decimal(a) / whole), str(Decimal(b) / whole)


def audit(case, which, margin):
    _, _, *results = work(*case)
    lo, hi = bounds(case, results[which])
    check(lo > 1 + margin, "bound not separated")
    print(("tickets", "order", "set")[which], case[1], *decimal_bounds((lo, hi)))


def main():
    for s in (F(1, 100), F(1, 3), F(1, 2), F(9, 10)):
        case = rare(s, F(1, 10**10), F(1, 10**7))
        audit(case, 0, F(1, 100))
        audit(case, 1, F(1, 2000))
    for s in (F(1, 1000), F(1, 10000)):
        case = rare(s, s**4, s**2, s)
        audit(case, 2, F(1, 100))
    print("ok", sys.version_info[:2])


if __name__ == "__main__":
    main()
