"""Separate rounding of a backup quotient from all other search operations.

Only the optional JAX comparison imports this module. All searches keep their
ordinary arrays and scatter updates. The temporary change is scoped to one
benchmark run and the original function is restored even on an exception.
"""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from arbolearn_jax._backup import _increment


def _wider_quotient(mean, sample, count):
    """Mirror _increment, widening just the division, then round before adding."""
    delta = 0.5 * sample - 0.5 * mean
    n = jnp.maximum(count, 1).astype(jnp.float64)
    return (delta.astype(jnp.float64) / n).astype(mean.dtype) * 2


@jax.jit
def _running(samples):
    """Apply the original JAX increment to a fixed sequence of returns."""

    def step(state, sample):
        mean, count = state
        count = count + 1
        mean = mean + _increment(mean, sample, count)
        return (mean, count), mean

    return jax.lax.scan(step, (jnp.float32(0), jnp.int32(0)), samples)[1]


def _edge(samples, action):
    n = len(samples)
    if not n:
        print(f"  slot {action} unvisited")
        return
    actual = np.asarray(_running(np.asarray(samples, np.float32)))
    direct = reciprocal = np.float32(0)
    first = None
    max_reciprocal_gap = 0.0
    for i, (sample, measured) in enumerate(zip(samples, actual, strict=True), 1):
        x = np.float32(sample)
        direct += (x - direct) / np.float32(i)
        reciprocal += (x - reciprocal) * (np.float32(1) / np.float32(i))
        max_reciprocal_gap = max(max_reciprocal_gap, abs(float(measured - reciprocal)))
        if first is None and measured != direct:
            first = f"sample {i} ({measured:.12g} vs {direct:.12g})"
    print(
        f"  slot {action} after {n} samples, exact {sum(samples)}/{n}, "
        f"JAX replay {actual[-1]:.12g}, division {direct:.12g}, "
        f"reciprocal product {reciprocal:.12g}, "
        f"largest replay vs product gap {max_reciprocal_gap:.3g}, "
        f"first replay vs division split {first}"
    )


def _describe(first, paths):
    stones, i, left, right = first
    depth = next(
        (j for j, (a, b) in enumerate(zip(left, right, strict=False)) if a != b),
        min(len(left), len(right)),
    )
    prefix = left[:depth]
    print(f"Fixed returns at {stones} stones, visit {i + 1}, parent {prefix}")
    for action in range(2):
        samples = [
            (-1) ** depth * reward
            for path, reward in paths[stones - 8][:i]
            if path[: depth + 1] == prefix + (action,)
        ]
        _edge(samples, action)


def experiment(budget, prefixes, first_split, first_mismatch, baseline, native):
    """Compare whole searches and replay the first split on a shared prefix."""
    reference, paths = native
    first = first_split(baseline[1], paths)
    if first is not None:
        _describe(first, paths)
    # prefixes constructs fresh static model functions, so JAX traces both
    # the tagged tree and its ordinary counterpart with the changed increment.
    with patch("arbolearn_jax._backup._increment", _wider_quotient):
        widened = prefixes(budget, False)
    for name, (result, decoded) in [
        ("original", baseline),
        ("wider quotient", widened),
    ]:
        changes = sum(
            x != y
            for a, b in zip(decoded, paths, strict=True)
            for x, y in zip(a, b, strict=True)
        )
        print(
            f"JAX f32 {name} vs Rust f32, "
            f"changed recommendations {np.count_nonzero(reference.action != result.action)}, "
            f"visit rows {np.count_nonzero((reference.visits != result.visits).any(-1))}, "
            f"paths {changes}"
        )
        mismatch, gap = first_mismatch(result, reference, 1e-6)
        if mismatch is None:
            print(f"  All six fields match with tolerance 1e-6, largest gap {gap:.3g}")
        else:
            print(f"  First field mismatch {mismatch}")
