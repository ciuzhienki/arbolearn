"""Recompute deterministic values and check the state permutation independently."""

import struct
from fractions import Fraction


def shuffle(bits, population):
    order = list(population)
    for n in range(len(order), 1, -1):
        while True:
            j, low = divmod(next(bits) * n, 1 << 64)
            if low >= (1 << 64) % n:
                break
        order[j], order[n - 1] = order[n - 1], order[j]
    return order


def bits(value):
    return struct.pack(">d", value).hex()


def deterministic(case):
    """Compute the fixed rows directly. A singleton backup has one rounding."""
    n = 128 if case in ("fresh", "even", "alternating", "descending") else 32
    actions = ["0"] * n
    if case == "alternating":
        sweeps, residual = 128, 1.0
        values = [0.0, 0.0] + [1.0] * (n - 2)
        actions[2:] = ["1"] * (n - 2)
    elif case == "descending":
        sweeps, residual = 128, 1.0
        values = [-128.0] * n
    else:
        tolerance = {"late": 0.4, "even": 0.19}.get(case, 1e-12)
        limit = {"cutoff": 10, "fresh": 18}.get(case, 1024)
        last = (1 << 48) + 1 if case == "offset" else 1
        discount = Fraction(0.9)
        v = w = 0.0
        for sweeps in range(limit + 1):
            a = float(discount * Fraction(v) + 1)
            b = float(discount * Fraction(w) + last)
            residual = max(abs(a - v), abs(b - w))
            if residual <= tolerance or sweeps == limit:
                break
            v, w = a, b
        values = [v] * (n - 1) + [w]
    return [str(sweeps), bits(residual), ",".join(map(bits, values)), ",".join(actions)]


def validate_outputs(rows, stream, check):
    fixed = {
        case: deterministic(case)
        for case in (
            "ties",
            "thin",
            "cutoff",
            "late",
            "offset",
            "fresh",
            "even",
            "alternating",
            "descending",
        )
    }
    for i, group in enumerate(rows):
        for case, values in fixed.items():
            check(group[case][11:15] == values, ("reference mismatch", i, case))
        original, other = group["storage"], group["shuffled"]
        order = shuffle(stream(int(original[2]) ^ 0x9DA2), range(24 * 17))
        check(original[11:13] == other[11:13], ("storage stop", i))
        for column in [13, 14]:
            values = other[column].split(",")
            check(
                original[column].split(",") == [values[j] for j in order],
                ("storage permutation", i, column),
            )
