"""Pack chronological row pairs for serial.cu. No numerical methods run here."""

import sys
from array import array
from math import isfinite


def difference(a, b):
    x = a - b
    y = x - a
    if not isfinite(x) or (a - (x - y)) + (-b - y) != 0.0:
        raise ValueError("coefficient rounding would lose a difference")
    return x


def pack(chains):
    """Each chain is (rows, [terminal_zero,terminal_one], price). A row is (p,r0,r1,q0,q1)."""
    b = len(chains)
    if b < 1 or sys.byteorder != "little" or array("d").itemsize != 8:
        raise ValueError("expected nonempty batch and little-endian binary64")
    h = len(chains[0][0])
    if h < 1 or h * b * 10 > 2**31 - 1:
        raise ValueError("bad horizon or batch")
    data = array("d", [0.0]) * (b * h * 10)
    tail = array("d", [0.0]) * (b * 3)
    for i, (rows, (c, y), price) in enumerate(chains):
        if len(rows) != h or not 2**-24 <= price <= 256 or not abs(c) <= 2**24:
            raise ValueError("outside chain domain")
        delta = difference(y, c)
        tail[i], tail[b + i], tail[2 * b + i] = c, delta, price
        bound = abs(delta)
        for t, (left, right) in enumerate(rows):
            for p, r0, r1, q0, q1 in (left, right):
                if not (
                    2**-20 <= p <= 1 - 2**-20
                    and abs(r0) <= 2**24
                    and abs(r1) <= 2**24
                    and 0 <= q0 <= 1
                    and 0 <= q1 <= 1
                ):
                    raise ValueError("outside row domain")
            p, r, u, a, v = left
            q, s, w, d, z = right
            bound += max(r, u, s, w) - min(r, u, s, w)
            for k, value in enumerate(
                (
                    r,
                    a,
                    difference(s, r),
                    difference(d, a),
                    difference(u, r),
                    difference(v, a),
                    p,
                    difference(w, s),
                    difference(z, d),
                    q,
                )
            ):
                data[(10 * t + k) * b + i] = value
        if not bound <= 2**24:
            raise ValueError("cumulative span")
    return data, tail
