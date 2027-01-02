"""Enumerate deterministic query kernels. No learner or experimental data is used."""

from fractions import Fraction as F

from moments import History, missed

RANGES = (range(252, 336), range(504, 672))
ISOLATED = (range(252, 274, 3), range(504, 547, 3))
SPARSE = {
    "U9": (1,) * 9,
    "S5": (0,) * 4 + (1,) * 5,
    "S7": (0,) * 2 + (1,) * 7,
    "E4": (3**8,) + tuple(4 ** (i - 1) * 3 ** (8 - i) for i in range(1, 9)),
}


def dates(t):
    parts = [divmod(j * t, 12) for j in range(4, 13)]
    due = 6 * t - sum(x for x, _ in parts)
    winners = sorted(range(9), key=lambda i: -parts[i][1])[:due]
    return tuple(x + int(i in winners) for i, (x, _) in enumerate(parts))


def controls(t):
    return {
        "Current": [0] * t + [1],
        "Mean": [1] * (t + 1),
        "Triangle": list(range(1, t + 2)),
        "Copy": [i // 14 + 1 if i % 14 == 0 else 0 for i in range(t + 1)],
    }


def queries(t):
    out = {}
    for name, weights in SPARSE.items():
        w = [0] * (t + 1)
        for i, value in zip(dates(t), weights, strict=True):
            w[i] = value
        out[name] = w
    out["Half"] = [0] * ((t + 1) // 2) + [1] * ((t + 2) // 2)
    return out | {k: v for k, v in controls(t).items() if k in ("Mean", "Triangle")}


def relative(w, a):
    sw, sa = sum(w), sum(a)
    num = sum((x * sa - y * sw) ** 2 for x, y in zip(w, a, strict=True))
    return F(num, sa * sa * sum(x * x for x in w))


def scores(stops):
    totals = {}
    for t in stops:
        for name, w in queries(t).items():
            row = totals.setdefault(name, [F()] * 6)
            for i, a in enumerate(controls(t).values()):
                row[i] += relative(w, a)
            for count in (2, 3):
                row[count + 2] += F(missed(w, count), sum(x * x for x in w))
    return {name: [value / len(stops) for value in row] for name, row in totals.items()}


def floor(stops, weights):
    """Lower bounds for two or three free linear combinations of the old prefix."""
    rows = [
        {
            i: v
            for i, v in zip(dates(t), weights, strict=True)
            if i < stops.start - 1 and v
        }
        for t in stops
    ]
    gram = [[sum(a[k] * b.get(k, 0) for k in a) for b in rows] for a in rows]

    def apply(x):
        return [sum(a * v for a, v in zip(row, x, strict=True)) for row in gram]

    x = [1] * len(rows)
    for _ in range(8):
        x = apply(x)
    upper = max(F(a, b) for a, b in zip(apply(x), x, strict=True))
    trace = sum(row[i] for i, row in enumerate(gram))
    power = len(stops) * sum(v * v for v in weights)
    return tuple(max(F(), (trace - size * upper) / power) for size in (2, 3))


def alternating(t):
    model = History.empty(3)
    for i in range(t):
        model.retire((-1) ** i)
    return model.query((-1) ** t, queries(t)["U9"])


def main():
    for stops, isolated in zip(RANGES, ISOLATED, strict=True):
        print(stops, *controls(0), "Two Three Lower2 Lower3")
        for name, results in scores(stops).items():
            if name in SPARSE:
                lower = floor(stops, SPARSE[name])
                if any(low > got for low, got in zip(lower, results[-2:], strict=True)):
                    raise ArithmeticError("inconsistent lower bound")
                results.extend(lower)
            print(name, *(f"{float(x):.6f}" for x in results))
        for m in (2, 3):
            bits = (32 * 227 * m + 128) // (227 * len(isolated)) + 1
            print("Counting", m, bits, F(8, 9 * 2**bits))
        mean, squared = alternating(stops.stop)
        print("Alternating", float(mean), float(squared) ** 0.5)


if __name__ == "__main__":
    main()
