"""Compare exact finite signals with the local calculation and its limits."""
# usage: python3 -BS flat_limits.py

from fractions import Fraction as F
from itertools import combinations, permutations

from estimate import Conditional
from flat import MENUS, edges, square
from numeric import kernel
from overlap import moments, require, settings
from swap import subsets


def vector(mat, delta):
    return [sum(a * b for a, b in zip(row, delta, strict=True)) for row in mat]


def discrepancy(mass, values, linear, e):
    return max(abs(mass * a / e - b) for a, b in zip(values, linear, strict=True))


def at_scale(p, s, a, delta, e):
    m = [a] * len(p)
    x = [a * (1 + e * d) for d in delta]
    require(all(s <= b <= 1 for b in x), "feasible")
    worst = [F(0)] * 4
    for k in range(1, len(p) + 1):
        for group in combinations(range(len(p)), k):
            total = [F(0)] * k
            probability = F(0)
            for order in permutations(group):
                weights = [p[i] for i in order]
                direction = [delta[i] for i in order]
                reference = Conditional(weights, [a] * k, [a] * k, s)
                mat = square(k)
                for i, row in reference.rows():
                    for j, w in enumerate(row):
                        if i != j:
                            edges(mat, i, j, w / 2)
                ordered = vector(mat, direction)
                probability += reference.probability
                for i, j in enumerate(order):
                    total[group.index(j)] += reference.probability * ordered[i]
                sample = Conditional(weights, [a] * k, [x[i] for i in order], s)
                for j, method in enumerate([None, kernel]):
                    error = discrepancy(1, sample.gradient(method), ordered, e)
                    worst[j] = max(worst[j], error)
            prior = [p[i] for i in group]
            teacher = [x[i] for i in group]
            observed = Conditional(prior, m[:k], teacher, s)
            prob, signal = observed.unordered()
            prob2, both = subsets(prior, s, m[:k], teacher)
            require(prob == prob2 == probability, "set probability")
            worst[2] = max(worst[2], discrepancy(prob, signal, total, e))
            worst[3] = max(worst[3], discrepancy(1, both, total, e))
    return worst


def diffuse(n, s):
    require(n > 0 and n % 2 == 0, "two equal groups")
    v = 1 - s
    t, d, b = moments(s, F(1))
    # Half at relative perturbation zero and half at -2. The squared
    # mean norm is 1/n. A guessed pair and a true pair have norms <= sqrt(2)/v.
    raw = (d + t) / 2 * F(n - 1, n) + b / n
    require(raw == 1 / v - F(1, n), "ceiling limit")
    collision = min(F(1), v / (s * s * n))
    return raw, raw - 8 * collision / (v * v)


def binary(s, r):
    # p=(r,1-r), student=(1,s), perturb only the rare score downwards.
    v = 1 - s
    u = r / (r + s * (1 - r))
    var = u * (1 - u)
    both = (1 - s * s) * r * (1 - r) / (s + v * v * r * (1 - r))
    return 2 * var * (1 / both - 1) * v


def main():
    menu = MENUS[1]
    p = [F(x, sum(menu)) for x in menu]
    peaks = [F(0)] * 4
    for s, a in settings():
        direction = [F(i if a == s else -i, 2) for i in range(3)]
        first = at_scale(p, s, a, direction, F(1, 1 << 28))
        last = at_scale(p, s, a, direction, F(1, 1 << 40))
        require(
            all(0 < y < x / 100 for x, y in zip(first, last, strict=True)), "derivative"
        )
        peaks = [max(x, y) for x, y in zip(peaks, last, strict=True)]
        print(s, a, *last)
    print("maximum gaps", *map(float, peaks))
    for s in sorted({s for s, _ in settings()}):
        raw, lower = diffuse(10**12, s)
        require(F(999, 1000) / (1 - s) < lower <= raw < 1 / (1 - s), "diffuse approach")
        print("diffuse", s, raw, lower)
    ratio = binary(F(1, 2), F(1, 1000))
    require(ratio > 1, "unequal scores")
    print("binary exception", ratio, float(ratio))


if __name__ == "__main__":
    main()
