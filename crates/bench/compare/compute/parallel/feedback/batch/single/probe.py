"""Propose counterexamples with positive subset recurrences and a centered error."""
# usage: python3 -B probe.py [--generations 300]

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "checks"))
from set_search import resolve, unpack


def tables(p, s, m, x):
    """Return set probabilities and unnormalized gradients for each menu."""
    batch, n = p.shape
    single = np.zeros((batch, 1 << n, 1), dtype=p.dtype)
    start = np.zeros((batch, 1 << n, n), dtype=p.dtype)
    more = np.zeros_like(start)
    for i in range(n):
        single[:, 1 << i, 0] = s * p[:, i]
    for i, j in combinations(range(n), 2):
        mask = (1 << i) | (1 << j)
        diff = (x[:, j] - m[:, j]) * m[:, i] - (x[:, i] - m[:, i]) * m[:, j]
        pair = m[:, i] * x[:, j] + m[:, j] * x[:, i]
        edge = s * p[:, i] * p[:, j] * diff / pair
        first = np.maximum(m[:, i], x[:, j])
        second = np.maximum(m[:, j], x[:, i])
        head = edge * (first + second)
        rest = edge * (
            first * (np.minimum(m[:, i], x[:, j]) - s)
            + second * (np.minimum(m[:, j], x[:, i]) - s)
        )
        start[:, mask, i] += head
        start[:, mask, j] -= head
        for k in range(n):
            more[:, mask | (1 << k), i] += rest * p[:, k]
            more[:, mask | (1 << k), j] -= rest * p[:, k]
    tail = resolve(np.concatenate((single, more), axis=2), (1 - s[:, None]) * p)
    rows = resolve(start + tail[:, :, 1:], p * (1 - x))
    return tail[:, :, 0], resolve(rows, p * (1 - m))


def score(p, s, m, x):
    probabilities, gradients = tables(p, s, m, x)
    mean = (p * m).sum(axis=1, keepdims=True)
    u = p * m / mean
    change = x - m
    z = (mean * change / m - (p * change).sum(axis=1, keepdims=True)) / (p * x).sum(
        axis=1, keepdims=True
    )
    centered = gradients[:, 1:] + probabilities[:, 1:, None] * (u * z)[:, None, :]
    risk = ((centered**2).sum(axis=2) / probabilities[:, 1:]).sum(axis=1)
    phi = np.where(
        abs(z) < 1e-4,
        z**2 * (0.5 - z / 6 + z**2 / 12 - z**3 / 20),
        (1 + z) * np.log1p(z) - z,
    )
    kl = np.sum(u * phi, axis=1)
    return np.divide((1 - s**2) * risk, 4 * kl, out=np.zeros_like(kl), where=kl > 0)


def search(n, local, seed, iterations):
    def objective(vector):
        return -score(*unpack(vector.T, n, local))

    fit = differential_evolution(
        objective,
        [(-20, 0)] * n + [(0, 1)] * (2 * n) + [(-12, 12)],
        maxiter=iterations,
        popsize=20,
        updating="deferred",
        vectorized=True,
        polish=False,
        tol=1e-10,
        rng=np.random.default_rng(seed),
    )
    p, s, m, x = unpack(fit.x[None, :], n, local)
    if not np.isfinite(fit.fun):
        raise ArithmeticError("inconclusive objective")
    return {
        "n": n,
        "local": local,
        "seed": seed,
        "generations": fit.nit,
        "best": float(-fit.fun),
        "p": p[0].tolist(),
        "s": float(s[0]),
        "m": m[0].tolist(),
        "x": x[0].tolist(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generations", type=int, default=300)
    args = cli.parse_args()
    np.seterr(divide="raise", invalid="raise", over="raise")
    for size in (3, 4, 5, 6):
        for near in (False, True):
            for key in (1729, 2718, 3141):
                row = search(size, near, key, args.generations)
                print(json.dumps(row, allow_nan=False), flush=True)
