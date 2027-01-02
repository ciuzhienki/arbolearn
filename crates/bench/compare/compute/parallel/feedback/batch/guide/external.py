"""Check the native UNU.RAN inverse on exactly representable integer intervals."""
# usage: python3 -B external.py X86

import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import scipy
from lookup import CASES, K, read
from scipy.stats.sampling import DiscreteGuideTable

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "discoveries/oracle"))
from portable import MASK, RNG, rotate


def stream(case, seed):
    rng = RNG(seed)
    weights = [rng.word() % 31 for _ in range(CASES[case])]
    if case == "peak":
        weights[len(weights) // 2] = 1 << 46
    if case == "sparse":
        weights = [x if i % 64 == 7 else 0 for i, x in enumerate(weights)]
    total = sum(weights)
    if not 0 < total < 1 << 51:
        raise ValueError(total)
    mask = (1 << (total - 1).bit_length()) - 1
    ranks = []
    while len(ranks) < K:
        digit = ((rng.word() << 64) | rng.word()) & mask
        if digit < total:
            ranks.append(digit)
    ends = np.cumsum(weights, dtype=np.int64)
    exact = np.searchsorted(ends, ranks, side="right")
    # Query inside each integer cell, never at a cumulative boundary.
    u = (np.asarray(ranks, dtype=float) + 0.5) / total
    return np.asarray(weights, dtype=float), u, exact


def comparison(case, seed, reference):
    weights, u, expected = stream(case, seed)
    value = 0
    for i in expected:
        value = (rotate(value, 9) + int(i)) & MASK
    if value != reference:
        raise ValueError("different query vector")
    setups, lookups = [], []
    for _ in range(5):
        t = perf_counter_ns()
        guide = DiscreteGuideTable(weights, random_state=seed)
        setups.append(perf_counter_ns() - t)
        t = perf_counter_ns()
        found = guide.ppf(u)
        lookups.append((perf_counter_ns() - t) / K)
        np.testing.assert_array_equal(found, expected)
    return median(setups[1:]), median(lookups[1:])


def run(path):
    signatures, _ = read(path)
    print("scipy", scipy.__version__, "numpy", np.__version__)
    for case in CASES:
        if case in {"long", "wide", "prefix"}:
            continue
        samples = [comparison(case, s, signatures[case, s]) for s in range(41, 49)]
        print(
            case, len(samples) * K, *map(median, zip(*samples, strict=True)), flush=True
        )
    # A positive final cell disappears in binary64. Both midpoints are 1.
    mass = 1 << 60
    pair = DiscreteGuideTable([mass, 1], random_state=41)
    u = [(2 * r + 1) / (2 * (mass + 1)) for r in (mass - 1, mass)]
    print("tail", u, pair.ppf(u).tolist())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
