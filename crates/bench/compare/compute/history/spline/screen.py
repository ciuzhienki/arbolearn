"""Deterministic development comparison with no sampled histories."""

from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
from math import comb, fsum, prod

from spline import Sketch

LAWS = {
    "Wide": ((3, 9), (1, 1)),
    "Smooth": ((2, 4, 6, 8, 10), (1, 1, 1, 1, 1)),
    "Skew": ((2, 4, 6, 8, 10), (1, 1, 2, 4, 8)),
    "Point": ((5,), (1,)),
}
WIDTHS = (2, 3)
LENGTHS = (1, 4, 9)


def kernel(a, b):
    """Integral of two unit hinges, or a constant represented by None."""
    if a is None:
        return 1.0 if b is None else (1 - b) ** 2 / 2
    if b is None:
        return (1 - a) ** 2 / 2
    l = 1 - max(a, b)
    return l**3 / 3 + abs(a - b) * l**2 / 2


def inner(f, g):
    return fsum(p * q * kernel(a, b) for a, p in f for b, q in g)


def loss(f, g):
    return max(0.0, (inner(f, f) + inner(g, g) - 2 * inner(f, g)) / 8)


def mix(mean, solo, n):
    return mean + (solo - mean) / n


def risks(terms, target, n):
    # Each compressed term is an independent contribution to a common linear basis.
    f = [(x, a * w) for w, part in terms for x, a in part]
    oracle = loss(f, target)
    solo = fsum(w * loss(part, target) for w, part in terms)
    return mix(oracle, solo, n), oracle, solo - oracle


def histograms(n, masses):
    if len(masses) == 1:
        yield (n,), masses[0] ** n
        return
    for count in range(n + 1):
        weight = comb(n, count) * masses[0] ** count
        for suffix, rest in histograms(n - count, masses[1:]):
            yield (count, *suffix), weight * rest


def centroid(caps, counts, width):
    bins = defaultdict(lambda: [0, 0])
    n = sum(counts)
    for x, qty in zip(caps, counts, strict=True):
        if qty:
            cell = min(width - 1, (x * width) // 12)
            bins[cell][0] += x * qty
            bins[cell][1] += qty
    return [(s / (12 * m), m / n) for s, m in bins.values()]


def cells(caps, masses, n, width, targets):
    values = [[], []]
    total = sum(masses) ** n
    count = 0
    for counts, w in histograms(n, masses):
        f = centroid(caps, counts, width)
        count += w
        for i, target in enumerate(targets):
            values[i].append((w / total) * loss(f, target))
    assert count == total
    return [fsum(v) for v in values]


def convolve(d, step):
    out = Counter()
    for (a, b), w in d.items():
        for (x, y), v in step.items():
            out[a + x, b + y] += w * v
    return out


def pooled(caps, masses, targets, stop):
    step = Counter({(x, x): w for x, w in zip(caps, masses, strict=True)})
    dist = Counter({(0, 0): 1})
    for t in range(1, stop + 1):
        dist = convolve(dist, step)
        mass = dist.total()
        by_cap = [(x / (12 * t), w / mass) for (x, _), w in dist.items()]
        yield [
            (loss(by_cap, target), fsum(w * loss([(x, 1)], target) for x, w in by_cap))
            for target in targets
        ]


def ordered(caps, masses, width, targets, stop):
    # A square of an average needs only the joint law of each pair of sorted rows.
    pairs = {ij: Counter() for ij in combinations_with_replacement(range(width), 2)}
    for ix in product(range(len(caps)), repeat=width):
        x = sorted(caps[i] for i in ix)
        w = prod(masses[i] for i in ix)
        for (j, k), counts in pairs.items():
            counts[x[j], x[k]] += w
    dist = {ij: Counter({(0, 0): 1}) for ij in pairs}
    for t in range(1, stop + 1):
        single, norms = [], []
        for (j, k), step in pairs.items():
            row = dist[j, k] = convolve(dist[j, k], step)
            mass = row.total()
            for (a, b), w in row.items():
                x, y = a / (12 * t), b / (12 * t)
                if j == k:
                    single.append((x, (w / mass) / width))
                mult = 1 if j == k else 2
                norms.append((w / mass) * mult * kernel(x, y) / width**2)
        norm = fsum(norms)
        yield [max(0, (norm + inner(q, q) - 2 * inner(q, single)) / 8) for q in targets]


def lower_bound(caps, masses, width, batches):
    if min(caps) == max(caps):
        return 0.0
    sample = [(a / 12, w / sum(masses)) for a, w in zip(caps, masses, strict=True)]
    mean = fsum(p * a for a, p in sample)
    variance = fsum(p * (a - mean) ** 2 for a, p in sample)
    rows = [[0.0, 0.0] for _ in range(width)]
    for row in product(sample, repeat=width):
        weight = prod(w for x, w in row)
        for j, (x, _) in enumerate(sorted(row)):
            rows[j][0] += weight * x
            rows[j][1] += weight * x**2
    b = sum(v - m**2 for m, v in rows) / (2 * width)
    a = b**2 * 12 / (max(caps) - min(caps))
    d = (1 - max(caps) / 12) * variance / width
    u = max(1 / batches, 1 - d / (2 * a))
    return (a * (1 - u) ** 2 + d * u) / 8


def panel(name, width, lengths):
    caps, masses = LAWS[name]
    mu = [(x / 12, m / sum(masses)) for x, m in zip(caps, masses, strict=True)]
    pooled_mean = fsum(x * w for x, w in mu)
    targets = [mu, [(pooled_mean, 1)]]
    interp, projected = [], []
    for x, w in mu:
        s = Sketch(width)
        s.add(1, -x, 1)
        assert all(-0.5 <= a <= 1.5 for a in s.nodes())
        interp.append((w, s.network(False)))
        projected.append((w, s.network()))
    hist = list(pooled(caps, masses, targets, max(lengths) * width))
    aligned = list(ordered(caps, masses, width, targets, max(lengths)))
    for t in lengths:
        n = width * t
        cell = cells(caps, masses, n, width, targets)
        bound = lower_bound(caps, masses, width, t)
        for i, target in enumerate(targets):
            sort = [row[i] for row in aligned[:t]]
            raw = [mix(*row[i], width) for row in hist[:t]]
            project, ideal, shrink = risks(projected, target, n)
            grid, _, _ = risks(interp, target, n)
            all_score, _, _ = risks([(w, [(x, 1)]) for x, w in mu], target, n)
            if i == 0:
                assert min(*raw, *sort) >= bound - 1e-10
            yield {
                "population": name,
                "contract": ("individual", "pooled")[i],
                "width": width,
                "batches": t,
                "raw": raw[-1],
                "raw_best": min(raw),
                "raw_length": raw.index(min(raw)) + 1,
                "sort": sort[-1],
                "sort_best": min(sort),
                "sort_length": sort.index(min(sort)) + 1,
                "bound": bound if i == 0 else "",
                "grid": grid,
                "cell": cell[i],
                "project": project,
                "mean": hist[n - 1][i][1],
                "all": all_score,
                "population_projection_error": ideal,
                "project_variance": shrink / n,
            }
