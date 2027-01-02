"""Check a repeated-input gradient as an algebraic sum and in one scalar order."""

from fractions import Fraction
from math import sqrt
from struct import Struct

SINGLE = Struct("!f")


def f32(value):
    return SINGLE.unpack(SINGLE.pack(value))[0]


def contract(inputs, adjoints, *, grouped, cast=Fraction):
    """Return XᵀG, with optional accumulation in first occurrence order."""
    width = len(adjoints[0])
    rows = list(zip(inputs, adjoints, strict=True))
    if grouped:
        sums = {}
        for x, g in rows:
            previous = sums.get(x, (0,) * width)
            sums[x] = tuple(cast(a + b) for a, b in zip(previous, g, strict=True))
        rows = sums.items()

    out = [[cast(0)] * width for _ in inputs[0]]
    for x, g in rows:
        for y, value in zip(out, x, strict=True):
            for j, delta in enumerate(g):
                y[j] = cast(y[j] + cast(value * delta))
    return tuple(map(tuple, out))


def scalar_step(weight, gradient):
    """One coordinate of Step::one at t=1, with zero moments and no shrink."""
    a = f32(1 - f32(0.9))
    b = f32(1 - f32(0.999))
    m = f32(a * gradient)
    v = f32(b * f32(gradient * gradient))
    root = f32(sqrt(b))
    correction = f32(root / a)
    eps = f32(f32(1e-5) * root)
    adjusted = f32(f32(m * correction) / f32(f32(sqrt(v)) + eps))
    return f32(weight - f32(f32(0.001) * adjusted))


def witness(grouped, offset=0):
    """Change only the reduction of the first matrix. Every target is terminal."""
    inputs = ((1,), (2,), (1,), (2,))
    actions = (0, 0, 1, 1)
    targets = (-1, -(2**-25), f32(offset - 1), f32(offset - 2**-26))
    # One active unit with zero input weight, bias one, and opposite output columns.
    output = (4, -4)
    bias = (-4, f32(4 + offset))
    db = 0
    dv, dc = [0, 0], [0, 0]
    adjoints = []
    for (x,), a, target in zip(inputs, actions, targets, strict=True):
        hidden = max(0, f32(f32(0 * x) + 1))
        q = f32(f32(hidden * output[a]) + bias[a])
        slope = f32(max(-1, min(1, f32(q - target))) / len(inputs))
        dv[a] = f32(dv[a] + f32(slope * hidden))
        dc[a] = f32(dc[a] + slope)
        g = f32(slope * output[a]) if hidden > 0 else 0
        db = f32(db + g)
        adjoints.append((g,))

    dw = contract(inputs, adjoints, grouped=grouped, cast=f32)[0][0]
    w = scalar_step(0, dw)
    b = scalar_step(1, db)
    predictions = []
    for x in (1, 2):
        h = max(0, f32(f32(w * x) + b))
        q = tuple(
            f32(f32(h * scalar_step(v, dv[a])) + scalar_step(bias[a], dc[a]))
            for a, v in enumerate(output)
        )
        predictions.append(q)
    return (dw, db, *dv, *dc), predictions


def costs(batch, unique, inputs, actions, hidden=127):
    """Count the indexed forward and backward products, apart from target refresh."""
    common = hidden * (unique * (inputs + actions) + 2 * batch)
    row = common + batch * inputs * hidden
    pooled = common + unique * inputs * hidden
    return row, pooled, (batch - unique) * hidden, 4 * unique * hidden


if __name__ == "__main__":
    for mode in (False, True):
        gradient, scores = witness(mode)
        print("Grouped" if mode else "Rows", gradient, [a - b for a, b in scores])
    for profile in ((148, 37, 48, 4), (44, 11, 16, 4), (55, 13, 13, 5)):
        print(profile, costs(*profile))
