"""Hand witnesses evaluated by exact backward induction, without a knot merger."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import pairwise


def scores(layer, x):
    return tuple([r + q * x for q, r in row] for row in layer)


def diff(layer, x):
    low, high = scores(layer, x)
    return max(high) - max(low)


def run(inside_out, x):
    for layer in inside_out:
        x = diff(layer, x)
    return x


def linear(h):
    a, c = Q(1, 2), Q(1, 4 * h)
    layer = ([(0, 0)], [(Q(1, 2), a / 2 - c), (1, -c)])
    assert 0 <= diff(layer, 0) < diff(layer, 1) <= 1
    xs = [Q(0), *(a + i * c for i in range(h)), Q(1)]
    ys = [run([layer] * h, x) for x in xs]
    for i in range(h + 1):
        slope = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
        assert slope == Q(1, 2 ** (h - i))
        mid = (xs[i + 1] + xs[i]) / 2
        assert run([layer] * h, mid) == (ys[i + 1] + ys[i]) / 2


def fold(m, n, scale, delta):
    new = delta * scale / n
    row = [[(Q(1, 8), 0)], [(Q(1, 8) + delta, (n - 1) * new)]]
    for i in range(1, n):
        cut = scale * Q(2 * i - n, n)
        menu = row[(i - 1) % 2]
        q, r = menu[-1]
        menu.append((q + 2 * delta, r - 2 * delta * cut))
    assert all(len(menu) == m and all(0 < q < 1 for q, _ in menu) for menu in row)
    return row, new


def exponential(m, h):
    n = 2 * m - 1
    delta = Q(3, 16) if m == 2 else Q(1, 2 * n)
    layers = []
    a = Q(1)
    for _ in range(h):
        row, a = fold(m, n, a, delta)
        layers.append(row)
    count = n**h
    for i in range(count + 1):
        x = Q(2 * i - count, count)
        assert run(layers, x) == (a if i % 2 else -a)


def boundaries():
    # State ranges overlap. Active slopes of the difference stay positive.
    q = Q(1, 4)
    layer = ([(0, 0), (2 * q, -2 * q)], [(q, 0), (3 * q, 0)])
    vals = [diff(layer, x) for x in (-1, 0, 1, 2)]
    assert [b - a for a, b in pairwise(vals)] == [q, 3 * q, q]
    assert [diff(layer[::-1], x) for x in (-1, 0, 1, 2)] == [-y for y in vals]

    # The difference cancels two simultaneous changes in the state values.
    layer = ([(q / 2, 0), (q, 0)], [(2 * q, 0), (5 * q / 2, 0)])
    for x in (-1, 0, 1):
        assert diff(layer, x) == 3 * q * x / 2
    assert max(scores(layer, -1)[0]) + max(scores(layer, 1)[0]) > 0

    # A flat interval exposes the first action, omitted by a strict hull.
    inner = ([(0, 0), (1, -1)], [(1, 0), (0, -1)])
    outer = ([(0, 0)], [(2 * q, -2 * q), (0, 0), (1, -1)])
    for x in (-2, -1, 0, 1, 2):
        row = scores(outer, diff(inner, x))[1]
        assert row.index(max(row)) == (0 if x >= 1 else 1)
        assert run([inner, outer], x) == 0


def shifted():
    """Check both signs of the exponential example, including both tails."""
    with localcontext() as context:
        context.prec = 80
        for c in map(Decimal, ("0.000001", "0.1", "1", "2", "4", "8", "100")):
            f0, f1 = -(-c).exp() / c, 1 - 1 / c
            slope = f1 - f0
            radius = min(1, c / 8)
            for i in range(33):
                y = Decimal(i) / 32
                chord = f0 + y * slope
                for x in (y - radius, y, y + radius):
                    t = min(1, max(0, x))
                    w = (c * (t - 1)).exp()
                    for sign in (-1, 1):
                        value = sign * (t - w / c + (x - t) * (1 - w))
                        s = sign * slope
                        error = abs(value - sign * chord)
                        bound = radius * (1 - abs(s)) if x == y else radius
                        assert error <= bound + Decimal("1e-60")
                        if c < Decimal("0.00001") and i == 16 and x == y:
                            assert error > Decimal("0.9999") * bound


def accepts(h, radius, margin, change):
    if h <= radius:
        return True
    return (margin + change) * (h - radius) ** 2 <= margin * (h + radius) ** 2


def raw_return():
    """Check the raw return and the tangent test on two smooth Bellman rows."""
    prior = (Q(99, 100), Q(1, 100))
    z = Q(11, 10)
    pi = [p / (z - q) for q, p in enumerate(prior)]
    assert sum(pi) == 1 and pi[1] == z - 1 == Q(1, 10)
    weights = [v * v / p for v, p in zip(pi, prior, strict=True)]
    d = weights[1] / sum(weights)
    assert d == Q(11, 20)
    second = 2 * ((1 - d) * d**2 / z + d * (1 - d) ** 2 / (z - 1))
    assert second == Q(99, 40)

    # With uniform prior and unit penalty the raw return uses sqrt(1 + x²).
    # The second state always goes to state one, so its return is x.
    h, radius = Q(3, 4), Q(1, 12)
    left, right, sigma = Q(1, 2), Q(4, 5), Q(2, 3)
    assert not accepts(h, radius, left, right - left)
    tangent = h * (sigma - left) * (right - sigma) / (right - left)
    slope = 1 - sigma
    assert tangent == (1 - slope) * radius == Q(1, 18)
    for i in range(25):
        t = Q(i, 72)
        x = 2 * t / (1 - t * t)
        root = (1 + t * t) / (1 - t * t)
        assert root**2 == 1 + x * x
        raw = (x + root - 1) / 2
        assert 0 <= sigma * x - raw <= tangent
        for y in (max(0, x - radius), min(h, x + radius)):
            assert abs((x - raw) - slope * y) <= radius


def adaptive():
    """Two convex quadratics on [0, 1]. Check every accepted gap exactly."""
    for endpoints in ((0, 0, 16, 63), (1, 31, 63, 63), (4, 16, 32, 60)):
        a, b, c, d = (Q(v, 64) for v in endpoints)
        k0, k1 = b - a, d - c
        # Use log 2 < 7/10 and log z <= z - 1 for the remaining factor.
        m = 1 - d + a
        ratio = (1 + k0 / m) * (1 + k1 / m)
        variation = 0
        while ratio >= 2:
            ratio /= 2
            variation += Q(7, 10)
        variation += ratio - 1
        for r in (Q(1, 2), Q(1, 512), Q(1, 4096)):
            cells = [(Q(0), Q(1))]
            count = 0
            while cells:
                left, right = cells.pop()
                mid, h = (left + right) / 2, right - left
                margin = 1 - (c + k1 * right) + (a + k0 * left)
                change = h * max(k0, k1)
                if not accepts(h, r, margin, change):
                    cells.extend(((left, mid), (mid, right)))
                    continue
                count += 1
                slope = c - a + (k1 - k0) * mid
                assert abs(k1 - k0) * h**2 / 8 <= (1 - slope) * r
            assert count == 1 or count**2 <= 9 * variation / (4 * r)


if __name__ == "__main__":
    boundaries()
    for h in (1, 2, 3, 4, 5, 16):
        linear(h)
    for m, h in ((2, 5), (3, 3), (4, 3)):
        exponential(m, h)
    shifted()
    raw_return()
    adaptive()
    print("Exact Bellman witnesses and high-precision shifted chord samples passed.")
