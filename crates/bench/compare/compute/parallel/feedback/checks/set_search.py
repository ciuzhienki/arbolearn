"""Search for counterexamples using positive subset recurrences. Requires SciPy and NumPy."""

import argparse
import json
import math
from itertools import combinations

import numpy as np
from scipy.optimize import differential_evolution


def resolve(start, weights):
    """Prepend any number of repeats to a law on sets, allowing vector weights."""
    out = start.copy()
    for mask in range(1, start.shape[1]):
        indices = [i for i in range(weights.shape[1]) if mask >> i & 1]
        previous = [mask ^ (1 << i) for i in indices]
        a = weights[:, indices]
        out[:, mask] += np.einsum("bi,bij->bj", a, out[:, previous])
        out[:, mask] /= 1 - a.sum(axis=1, keepdims=True)
    return out


def tables(p, s, m, x):
    """Mass and unnormalized mean increment on each nonempty observed set."""
    batch, n = p.shape
    v = 1 - s
    m_total = (p * m).sum(axis=1)
    q = v * m_total / (s + v * m_total)
    single = np.zeros((batch, 1 << n, 1))
    core = np.zeros((batch, 1 << n, n))
    after = np.zeros_like(core)
    for i in range(n):
        single[:, 1 << i, 0] = s * p[:, i]
    for i, j in combinations(range(n), 2):
        mask = (1 << i) | (1 << j)
        left = x[:, i] * m[:, j]
        right = x[:, j] * m[:, i]
        # Subtract first when the two input arrays are almost identical.
        diff = (x[:, i] - m[:, i]) * m[:, j] - (x[:, j] - m[:, j]) * m[:, i]
        edge = v * s / q * p[:, i] * p[:, j] * diff / (left + right)
        first = edge * (m[:, i] + m[:, j])
        residual = edge * ((x[:, i] - s) * m[:, j] + (x[:, j] - s) * m[:, i])
        core[:, mask, i] = first
        core[:, mask, j] = -first
        for k in range(n):
            after[:, mask | (1 << k), i] += residual * p[:, k]
            after[:, mask | (1 << k), j] -= residual * p[:, k]
    tail = resolve(np.concatenate((single, after), axis=2), v[:, None] * p)
    probabilities = tail[:, :, 0]
    teacher = resolve(core + tail[:, :, 1:], p * (1 - x))
    return probabilities, resolve(teacher, v[:, None] * p * (1 - m))


def relative(p, s, m, x):
    probs, sums = tables(p, s, m, x)
    total = (p * m).sum(axis=1, keepdims=True)
    u = p * m / total
    change = x - m
    shift = (p * change).sum(axis=1, keepdims=True)
    z = (change * total / m - shift) / (p * x).sum(axis=1, keepdims=True)
    # Center before squaring. Evaluate h near one by its power series.
    error = sums[:, 1:] - probs[:, 1:, None] * (u * z)[:, None, :]
    risk = (np.square(error).sum(axis=2) / probs[:, 1:]).sum(axis=1)
    h = np.where(
        abs(z) < 0.0001,
        z**2 * (0.5 - z / 6 + z**2 / 12 - z**3 / 20),
        (1 + z) * np.log1p(z) - z,
    )
    kl = np.sum(u * h, axis=1)
    return np.divide((1 - s**2) * risk, 4 * kl, out=np.zeros_like(kl), where=kl > 0)


def unpack(points, n, local):
    a, b, c, d = np.split(points, (n, 2 * n, 3 * n), axis=1)
    p = np.exp(a)
    p /= p.sum(axis=1, keepdims=True)
    s = 1 / (1 + np.exp(d))
    m = s**b
    x = s**c
    if local:
        x = m + 0.0001 * (x - m)
    return p, s[:, 0], m, x


def search(n, local, seed, generations):
    def objective(vector):
        return -relative(*unpack(vector.T, n, local))

    bounds = [(-16, 0)] * n + [(0, 1)] * (2 * n) + [(-9, 9)]
    result = differential_evolution(
        objective,
        bounds,
        maxiter=generations,
        popsize=20,
        updating="deferred",
        vectorized=True,
        polish=False,
        tol=1e-10,
        rng=np.random.default_rng(seed),
    )
    p, s, m, x = unpack(result.x[None, :], n, local)
    best = float(-result.fun)
    if not math.isfinite(best):
        raise ArithmeticError("inconclusive objective")
    return {
        "n": n,
        "local": local,
        "seed": seed,
        "generations": result.nit,
        "best": best,
        "p": p[0].tolist(),
        "s": float(s[0]),
        "m": m[0].tolist(),
        "x": x[0].tolist(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generations", type=int, default=240)
    opts = cli.parse_args()
    for n in (3, 4):
        for local in (False, True):
            for seed in (581, 601, 659):
                report = search(n, local, seed, opts.generations)
                print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
