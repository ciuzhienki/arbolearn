"""Certify the serial solutions of the stated binary models with integer bounds."""

import sys
from math import isqrt

import oracle

# Every input is an integer multiple of 1/S on this grid.
S = 1 << 200
FAMILIES = ("Reset", "Stay", "Flip", "Wait", "Switch")


def models():
    for name in FAMILIES:
        for h in (32, 128, 512, 2048):
            for inverse in (4, 64, 4096):
                yield name, h, inverse
            if name == "Wait" and 4 * h not in (4, 64, 4096):
                yield name, h, 4 * h


def root(d, t, w, scale=1):
    """Enclose the square root in the larger eigenvalue with integer endpoints."""
    # d is the signed gap, t the penalty, and w eight times the prior on one.
    z = ((d + (w - 4) * (t // 4)) ** 2 + w * (8 - w) * (t // 4) ** 2) * scale**2
    a = isqrt(z)
    return a, a + int(a * a != z)


def value(q0, q1, t, w):
    # The root exceeds the absolute shifted gap, so both derivatives are positive.
    lo, hi = root(q1 - q0, t, w)
    b = q0 + q1 - t
    return (b + lo) // 2, (b + hi + 1) // 2


def posterior(d, t, w):
    # For nonzero gap d recover the probability from V(0,d)/d.
    if not d:
        return (w * S // 8,) * 2
    u, v = root(d, t, w, S)
    if d < 0:
        u, v = v, u
    lower = ((d - t) * S + u) // (2 * d)
    upper = -(((t - d) * S - v) // (2 * d))

    def sign(y):
        return t * S * (8 * y - w * S) - 8 * d * y * (S - y)

    # The unique zero in the unit interval is increasing in the gap.
    if not 0 <= lower <= upper <= S or not sign(lower) <= 0 <= sign(upper):
        raise ArithmeticError("posterior outside bracket")
    return lower, upper


def inputs(name, h, j, s, a):
    if name == "Wait":
        return 64 * s * a, -(S // (4 * h)) * s * a
    if name == "Switch":
        bonus = 16 * (-1) ** (j // 17) + (13 * j) % 11 - 5
        return 64 * (s ^ a), (s * bonus - 128 * a) * (S // 256)
    pay = ((17 * j + 11 * s + 7 * a) % 23 - 11) * (S // 16)
    if name == "Reset":
        return 16 * (1 + s + a), pay
    u = 63 * s + a
    return (64 - u if name == "Flip" else u), pay


def bounds(name, h, inverse):
    """Yield intervals for each state in reverse time without storing history."""
    if (
        name not in FAMILIES
        or h <= 0
        or inverse <= 0
        or S % (4 * h)
        or S % (8 * inverse)
    ):
        raise ValueError("model outside the integer grid")
    states = ((0, 0), (S, S))
    t = S // inverse
    for j in reversed(range(h)):
        cur = []
        for s in (0, 1):
            w = 4 if name in ("Wait", "Switch") else 1 + (5 * j + 3 * s) % 7
            q = []
            for a in (0, 1):
                p, pay = inputs(name, h, j, s, a)
                low = (64 - p) * states[0][0] + p * states[1][0]
                high = (64 - p) * states[0][1] + p * states[1][1]
                q.append((pay + low // 64, pay + (high + 63) // 64))
            gap = q[1][0] - q[0][1], q[1][1] - q[0][0]
            prob = posterior(gap[0], t, w)[0], posterior(gap[1], t, w)[1]
            cash = value(q[0][0], q[1][0], t, w)[0], value(q[0][1], q[1][1], t, w)[1]
            cur.append((cash, prob, gap))
        states = [row[0] for row in cur]
        yield j, cur


def check(key, serial):
    """Certify each oracle rounding and bound absolute error of serial output."""
    fine = oracle.solve(*key)
    if len(fine) != key[1] or len(serial) != key[1]:
        raise ArithmeticError("wrong horizon")
    worst = [0, 0, 0]
    for j, brackets in bounds(*key):
        for s, (row, ref, test) in enumerate(
            zip(brackets, fine[j], serial[j], strict=True)
        ):
            for i, ((lo, hi), f, x) in enumerate(zip(row, ref, test, strict=True)):
                if not (lo <= hi and lo / S == f == hi / S):
                    raise ArithmeticError((key, j, s, i, "oracle rounding"))
                a, b = x.as_integer_ratio()
                distance = max(abs(a * S - b * lo), abs(a * S - b * hi))
                if distance * 10**9 > b * S:
                    raise ArithmeticError((key, j, s, i, "serial error"))
                worst[i] = max(worst[i], (distance + b - 1) // b)
    return worst


def check_model(name, horizon, rows):
    """Check all rewards and transitions against the integer specification."""
    if len(rows) != horizon:
        raise ArithmeticError("wrong model length")
    for j, pair in enumerate(rows):
        for s, state in zip((0, 1), pair, strict=True):
            w = 4 if name in ("Switch", "Wait") else 1 + (5 * j + 3 * s) % 7
            if state.prior != w / 8:
                raise ArithmeticError("prior mismatch")
            for a in range(2):
                u, pay = inputs(name, horizon, j, s, a)
                if state.transition[a] != u / 64 or state.rewards[a] != pay / S:
                    raise ArithmeticError("outcome mismatch")


def main():
    if sys.argv[1:] != ["--check"]:
        raise SystemExit("usage: interval.py --check")
    import solver

    count = 0
    for key in models():
        name, h, inverse = key
        rows = solver.model(name, h)
        check_model(name, h, rows)
        check(key, solver.serial(rows, 1 / inverse))
        count += 1
    if count != 64:
        raise ArithmeticError("unexpected number of models")
    print(f"Checked both serial implementations on {count} models.")


if __name__ == "__main__":
    main()
