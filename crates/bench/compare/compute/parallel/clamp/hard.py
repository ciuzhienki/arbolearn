"""Compare two-state hard Bellman values by exact induction and suffix scans."""

from fractions import Fraction as F
from operator import add
from typing import NamedTuple

from scan import Clip, envelope, scan, suffix

HORIZONS = (32, 128, 512, 2048)
TRANSITIONS = {
    "Reset": (16, 32, 32, 48),
    "Stay": (0, 1, 63, 64),
    "Flip": (64, 63, 1, 0),
    "Wait": (0, 0, 0, 64),
    "Switch": (0, 64, 64, 0),
}
TERMINAL = (F(0), F(1))


class Trace(NamedTuple):
    values: list
    gaps: list
    actions: list


def switch_shift(t):
    return F(1 if (t // 17) % 2 == 0 else -1, 16) + F((13 * t) % 11 - 5, 256)


def reward(name, horizon, t, s, a):
    if name == "Wait":
        return F(-s * a, 4 * horizon)
    if name == "Switch":
        return s * switch_shift(t) - F(a, 2)
    return F((17 * t + 11 * s + 7 * a) % 23 - 11, 16)


def model(name, horizon):
    ps = tuple(F(x, 64) for x in TRANSITIONS[name])
    return [
        tuple(
            tuple((ps[2 * s + a], reward(name, horizon, t, s, a)) for a in (0, 1))
            for s in (0, 1)
        )
        for t in range(horizon)
    ]


def backward(rows):
    """Propagate the full two-vector with both original actions at every step."""
    values = [TERMINAL]
    gaps, actions = [], []
    for level in reversed(rows):
        lo, hi = values[-1]
        scores = [[r + (1 - p) * lo + p * hi for p, r in state] for state in level]
        values.append(tuple(max(x) for x in scores))
        gaps.append(tuple(b - a for a, b in scores))
        actions.append(tuple(x.index(max(x)) for x in scores))
    return Trace(values[::-1], gaps[::-1], actions[::-1])


def immediate(level):
    """The three periodic models permit the immediate winner at every level."""
    (p, a), (q, b) = [max(row, key=lambda x: x[1]) for row in level]
    return Clip(q - p, b - a)


def planned(name, rows):
    compile_step = envelope if name in ("Switch", "Wait") else immediate
    steps = [compile_step(row) for row in rows]
    xs, first = scan(steps, TERMINAL[1] - TERMINAL[0])
    offsets, gaps, actions = [], [], []
    for level, x in zip(rows, xs[1:], strict=True):
        (a, b), (c, d) = [[r + p * x for p, r in state] for state in level]
        offsets.append(max(a, b))
        gaps.append((b - a, d - c))
        actions.append((int(b > a), int(d > c)))
    low, second = suffix(offsets, TERMINAL[0], add, add)
    values = [(v, v + x) for v, x in zip(low, xs, strict=True)]
    return Trace(values, gaps, actions), first, second


def matrix(level):
    if any(p not in (0, 1) for row in level for p, _ in row):
        raise ValueError("requires deterministic successors")
    return tuple(
        tuple(max((r for p, r in row if p == k), default=None) for k in (0, 1))
        for row in level
    )


def max_plus(left, right):
    """None denotes an unreachable successor."""
    return tuple(
        tuple(
            max(
                (a + b for a, b in zip(row, col) if a is not None and b is not None),
                default=None,
            )
            for col in zip(*right, strict=True)
        )
        for row in left
    )


def matvec(mat, vector):
    return tuple(
        max(a + b for a, b in zip(row, vector, strict=True) if a is not None)
        for row in mat
    )


def check(name, horizon):
    rows = model(name, horizon)
    expected = backward(rows)
    actual, first, second = planned(name, rows)
    if expected != actual:
        raise ArithmeticError(f"Bellman mismatch at {name}, horizon {horizon}")
    if first != second or first != (max(0, horizon - 2), horizon):
        raise ArithmeticError("unexpected work")
    if name in ("Switch", "Wait"):
        values, work = suffix(list(map(matrix, rows)), TERMINAL, max_plus, matvec)
        if values != expected.values or work != first:
            raise ArithmeticError("matrix mismatch")
    change = 0
    for level, pair in zip(rows, actual.actions, strict=True):
        for state, a in zip(level, pair, strict=True):
            change += a != int(state[1][1] > state[0][1])
    ties = sum(g == 0 for pair in actual.gaps for g in pair)
    peak = max(abs(b - a) for a, b in actual.values)
    if name not in ("Switch", "Wait") and (change or ties):
        raise ArithmeticError("immediate reward rule failed")
    return ties, change, peak, first


if __name__ == "__main__":
    print(
        "family",
        "H",
        "ties",
        "changed",
        "max_gap",
        "compositions",
        "applications",
        "scan_depth",
        sep="\t",
    )
    for name in TRANSITIONS:
        for h in HORIZONS:
            ties, changed, peak, work = check(name, h)
            print(
                name,
                h,
                ties,
                changed,
                f"{float(peak):.10g}",
                *work,
                2 * (h.bit_length() - 1),
                sep="\t",
            )
