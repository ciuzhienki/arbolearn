"""Check finite enclosures against exact values, including all local policies."""

import math
import subprocess
import sys
from fractions import Fraction as F
from itertools import chain, product
from pathlib import Path

EPS = F(1, 100000)
TINY = math.ulp(0.0)
ALMOST_ONE = math.nextafter(1.0, 0.0)
MAX = sys.float_info.max


def expect(y, v):
    return (1 - y) * v[0] + y * v[1]


def tangent(a, t, x, q):
    h = x * x / a
    total = h + (1 - x) ** 2 / (1 - a)
    return expect(h / total, q) - t * (1 - 1 / total)


def chain_case(scale, mode):
    # Specify exact posterior y and gap g at each row first. Solve for prior and immediate rewards by hand.
    terminal = (-scale / 4, 3 * scale / 4)
    following = [terminal] * 4
    original = []
    for i in reversed(range(5)):
        layer = []
        for s in range(2):
            k = 2 * i + s
            q0 = F((3 * k) % 9, 8)
            q1 = F((5 * k + 3) % 9, 8)
            y = (F(1, 8), F(3, 4), F(1, 2), F(1, 4), F(7, 8))[k % 5]
            t = scale / 2
            g = t * (1, -1, F(1, 2), F(-1, 2))[k % 4]
            a = y - g / t * y * (1 - y)
            base = (k - 4) * scale / 8
            r0 = base - expect(q0, following[2])
            r1 = base + g - expect(q1, following[2])
            action = [(r0 + expect(q0, v), r1 + expect(q1, v)) for v in following]
            assert action[2] == (base, base + g)
            if mode == "exact":
                x = y
            elif mode == "threshold":
                x = F(float(y) + (9.999e-6 if s else -1.0001e-5))
            else:
                x = (F(0), F(1), F(1, 4), F(5, 8))[k % 4]
            j = expect(x, action[0])
            z = tangent(a, t, x, action[1])
            v = expect(y, action[2])
            w = max(action[3])
            u = v if mode == "exact" else v + scale / 8
            d = -g if mode == "wrong" and k == 0 else g
            payload = (a, t, r0, r1, q0, q1, x, u, d, int(d > 0))
            layer.append((payload, (j, z, v, w, v - j, w - j, g), y))
        following = list(zip(*(r[1][:4] for r in layer), strict=True))
        original.append(layer)
    return terminal, list(reversed(original))


def encode(case):
    width, (terminal, rows) = case
    data = [*terminal, *(x for pair in rows for payload, _, _ in pair for x in payload)]
    assert all(F(float(x)) == x for x in data)
    return " ".join(map(str, [len(rows), width, *map(float, data)]))


def read_line(lines, k):
    values = list(map(float, next(lines).split()))
    assert len(values) == k and all(map(math.isfinite, values))
    return list(map(F, values))


def check(case, lines):
    width, (_, rows) = case
    val, loss, error, ok, count = read_line(lines, 5)
    assert min(val, loss, error) >= 0
    exact_policy = all(row[0][6] == row[2] for row in chain.from_iterable(rows))
    flags = []
    for payload, targets, y in chain.from_iterable(rows):
        a, t, _, _, _, _, x, u, d, choice = payload
        assert y * (1 - y) * targets[-1] == t * (y - a)
        result = read_line(lines, 18)
        for i, exact in enumerate(targets):
            lo, hi = result[2 * i : 2 * i + 2]
            assert lo <= exact <= hi, (width, i, float(lo), float(exact), float(hi))
            # This width check concerns the manufactured chains only. The hard controller need not agree.
            if exact_policy and i not in (3, 5):
                assert hi - lo < t / 10**10
        assert val >= result[14] >= abs(targets[2] - u)
        assert loss >= abs(targets[4])
        assert error >= result[15] >= abs(targets[-1] - d)
        good, near = result[-2:]
        assert good in (0, 1) and near in (0, 1)
        if good:
            assert choice == (targets[-1] > 0) == (d > 0)
        if near:
            assert abs(x - y) <= EPS
        flags.append((good, near))
    assert ok == all(p for _, p in flags)
    assert count == sum(1 - s for s, _ in flags)
    return int(ok), int(count)


def single_step(worker):
    # R(Q) is (g − t + sqrt(discriminant))/2 for scores (0, g). Compare by exact squaring.
    rows = []
    for scale, a, x in product(
        (F(2) ** -600, F(1), F(2) ** 600), (F(1, 2), F(1, 2**40)), (F(0), F(3, 8), F(1))
    ):
        layer = []
        for g in (-3 * scale, 3 * scale / 2):
            layer.append(((a, scale, 0, g, 0, 0, x, 0, g, int(g > 0)), None, None))
        rows.append((1, ((0, 0), [layer])))
    # Challenge the branch with negative A at small price, very rare priors, exact ties, and nearly saturated deployment.
    sub = 2.0**-1030
    for price, prior, policy, gap in (
        (TINY, 0.5, TINY, 1),
        (TINY, 0.5, ALMOST_ONE, 1),
        (sub, 0.5, 0, 2.0**600),
        (sub, 0.5, 1, 2.0**600),
        (sub, sub, sub, 0),
        (1, sub, TINY, 1),
        (1, ALMOST_ONE, ALMOST_ONE, 0),
        (sub, ALMOST_ONE, TINY, sub),
    ):
        layer = []
        a, scale, x = map(F, (prior, price, policy))
        for g in (-F(gap), F(gap)):
            layer.append(((a, scale, 0, g, 0, 0, x, 0, g, int(g > 0)), None, None))
        rows.append((1, ((0, 0), [layer])))
    data = "\n".join(map(encode, rows)) + "\n"
    p = subprocess.run(
        [worker], input=data, text=True, check=True, capture_output=True, timeout=10
    )
    lines = iter(p.stdout.splitlines())
    for _, (_, layers) in rows:
        val, loss, error, _, uncertain = read_line(lines, 5)
        assert error >= 0 and uncertain == 0
        for payload, _, _ in layers[0]:
            a, t, _, g, _, _, x, _, _, _ = payload
            j = x * g
            w = max(0, g)
            values = read_line(lines, 18)
            assert values[16] == 1 and 0 <= values[15] <= error
            for k, num in (
                (0, j),
                (2, tangent(a, t, x, (0, g))),
                (6, w),
                (10, w - j),
                (12, g),
            ):
                assert values[k] <= num <= values[k + 1]
            disc = (g - t) ** 2 + 4 * a * t * g
            for offset, lo, hi in (
                (0, values[4], values[5]),
                (j, values[8], values[9]),
                (0, -val, val),
                (0, -values[14], values[14]),
                (j, -loss, loss),
            ):
                left = 2 * (lo + offset) - g + t
                right = 2 * (hi + offset) - g + t
                assert right >= 0 and max(left, 0) ** 2 <= disc <= right**2
            if values[17]:
                l, h = x - EPS, x + EPS
                assert (l <= 0 or t * (l - a) <= g * l * (1 - l)) and (
                    h >= 1 or t * (h - a) >= g * h * (1 - h)
                )
    assert next(lines, None) is None
    print(f"Checked {len(rows) * 2} one-step returns by exact squaring.")


def primitives(worker):
    # The expressions are multi-affine except division by a strictly positive interval. In all four cases the extrema occur at corners.
    def pt(x):
        return (x, x)

    ordinary = [
        (pt(0.1), pt(0.2)),
        (pt(-TINY), pt(0.5)),
        ((-0.0, TINY), pt(3.0)),
        ((-3.125, 8.5), (0.7, 2.0)),
        ((-8.5, -3.125), (0.7, 2.0)),
        ((-2.0, 1.0), (-0.75, 0.5)),
    ]
    cases = [
        (op, (a, b))
        for op in ("plus", "times", "over")
        for a, b in ordinary
        if op != "over" or b[0] > 0
    ]
    cases.extend(
        [
            ("plus", (pt(-MAX), pt(MAX))),
            ("over", (pt(TINY), pt(2.0))),
            ("times", (pt(MAX), pt(-0.0))),
            ("over", (pt(-0.0), pt(TINY))),
        ]
    )
    for p in (pt(-0.0), pt(TINY), pt(0.5), pt(ALMOST_ONE), pt(1.0), (TINY, ALMOST_ONE)):
        for a, b in (
            (pt(-MAX), pt(MAX)),
            (pt(MAX), pt(-MAX)),
            ((-0.1, 0.3), (-0.7, 0.9)),
            (pt(TINY), pt(-TINY)),
        ):
            cases.append(("mix", (a, b, p)))
    rejected = [
        ("plus", (pt(MAX), pt(MAX))),
        ("times", (pt(-MAX), pt(2.0))),
        ("over", (pt(1.0), (0.0, 0.5))),
        ("over", (pt(MAX), pt(TINY))),
        ("mix", (pt(0.0), pt(1.0), (-TINY, 1.0))),
    ]
    data = "".join(
        op + " " + " ".join(map(str, chain.from_iterable(args))) + "\n"
        for op, args in cases + rejected
    )
    process = subprocess.run(
        [worker, "--intervals"],
        input=data,
        text=True,
        check=True,
        capture_output=True,
        timeout=10,
    )
    lines = iter(process.stdout.splitlines())
    operations = {
        "plus": lambda a, b: a + b,
        "times": lambda a, b: a * b,
        "over": lambda a, b: a / b,
        "mix": lambda a, b, p: (1 - p) * a + p * b,
    }
    for op, args in cases:
        exact = [operations[op](*map(F, corner)) for corner in product(*args)]
        lo, hi = read_line(lines, 2)
        assert lo <= min(exact) <= max(exact) <= hi, (op, args, lo, hi)
    assert list(lines) == ["range"] * len(rejected)
    print(
        f"Checked {len(cases)} interval primitives and {len(rejected)} required rejections."
    )


def checks(worker):
    cases = [
        (width, chain_case(F(2) ** power, mode))
        for power in (-600, 0, 600)
        for mode in ("exact", "threshold", "wrong")
        for width in (1, 2, 3, 5)
    ]
    data = "\n".join(map(encode, cases)) + "\n"
    p = subprocess.run(
        [worker], input=data, text=True, check=True, capture_output=True, timeout=10
    )
    lines = iter(p.stdout.splitlines())
    for case in cases:
        _, (_, rows) = case
        ok, count = check(case, lines)
        if all(row[0][6] == row[2] for row in chain.from_iterable(rows)):
            assert ok and count == 0
        else:
            assert not ok
    assert next(lines, None) is None
    print(
        f"Checked {len(cases)} chains, each with ten states and seven intervals per state."
    )


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("run without -O")
    checks(Path(sys.argv[1]).resolve())
    single_step(Path(sys.argv[1]).resolve())
    primitives(Path(sys.argv[1]).resolve())
