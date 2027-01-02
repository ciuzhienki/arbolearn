"""Vectorized target references with independent scalar checks."""

import math

import numpy as np


def root_inputs(batch, width, double, zero_critic=0.0, *, seed=20261221):
    """Scores with ties and a nonempty legal set in each row."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((batch, width)).round(1)
    mask = rng.random(q.shape) > 0.2
    mask[:, :4] = True
    counts = rng.integers(1, 1000, size=q.shape, dtype=np.uint32)
    critic = rng.standard_normal(q.shape) if double else None
    if double and zero_critic:
        critic[rng.permutation(batch)[: round(zero_critic * batch)]] = 0.0
    return (q, mask, counts, critic)


def weights(rule, q, visits, legal, temperature):
    """Unnormalized mass per legal action in stable descending score order."""
    slots = sorted(legal, key=q.__getitem__, reverse=True)
    top = q[slots[0]]
    if rule == "visits":
        return {i: int(visits[i]) for i in slots}
    if rule == "argmax":
        return {slots[0]: 1}
    if rule == "boltzmann":
        return {i: math.exp(float(q[i] - top) / temperature) for i in slots}
    if rule == "elite":
        cutoff = q[slots[3]]
        above = [i for i in slots if q[i] > cutoff]
        ties = [i for i in slots if q[i] == cutoff]
        mass = dict.fromkeys(above, 1.0)
        mass.update(dict.fromkeys(ties, (4 - len(above)) / len(ties)))
        return mass
    if rule in {"greedy", "epsilon"}:
        ties = [i for i in slots if q[i] == top]
        epsilon = 0.1 if rule == "epsilon" else 0.0
        mass = dict.fromkeys(slots, epsilon / len(slots))
        for i in ties:
            mass[i] += (1 - epsilon) / len(ties)
        return mass
    raise ValueError(rule)


def check_reference(rule, inputs, outputs, temperature=0.25):
    """Check sampled roots outside the timed loop, including all their slots."""
    scores, mask, visits, critic = inputs
    payoffs = scores if critic is None else critic
    rows, width = scores.shape
    for row in sorted({0, rows // 2, rows - 1}):
        legal = [i for i in range(width) if mask[row, i]]
        mass = weights(rule, scores[row], visits[row], legal, temperature)
        total = math.fsum(mass.values())
        value = math.fsum(v * float(payoffs[row, i]) for i, v in mass.items()) / total
        observed = outputs[-1][row]
        if not abs(value - observed) <= 2e-12:
            raise AssertionError((rule, row, value, observed))
        if len(outputs) == 2:
            for i in range(width):
                expected = mass.get(i, 0.0) / total
                observed = outputs[0][row, i]
                if not abs(expected - observed) <= 2e-12:
                    raise AssertionError((rule, row, i, expected, observed))


def target(rule, values_only=False, native_only=False, temperature=0.25):
    if native_only:
        xp = np

        def fourth(x):
            return np.partition(x, -4, axis=1)[:, -4:-3]

        def wrap(fn):
            return fn
    else:
        import jax
        import jax.numpy as jnp

        xp = jnp

        def fourth(x):
            return jax.lax.top_k(x, 4)[0][:, -1:]

        wrap = jax.jit

    @wrap
    def compute(q, mask, counts, critic=None):
        values = xp.where(mask, q, -xp.inf)
        if values_only:
            # Give the reference the same opportunity to skip the policy.
            payoff = q if critic is None else critic
            if rule == "visits":
                w = xp.where(mask, counts, 0).astype(q.dtype)
                return ((w * payoff).sum(axis=1) / w.sum(axis=1),)
            if rule == "argmax":
                if critic is None:
                    return (values.max(axis=1),)
                best = xp.argmax(values, axis=1, keepdims=True)
                return (xp.take_along_axis(critic, best, axis=1)[:, 0],)
            if rule in {"greedy", "epsilon"}:
                high = values.max(axis=1)
                if critic is not None:
                    ties = values == high[:, None]
                    high = xp.where(ties, critic, 0).sum(axis=1) / ties.sum(axis=1)
                if rule == "greedy":
                    return (high,)
                mean = xp.where(mask, payoff, 0).sum(axis=1) / mask.sum(axis=1)
                return (high * 0.9 + mean * 0.1,)
        if rule == "visits":
            w = xp.where(mask, counts, 0).astype(q.dtype)
            p = w / w.sum(axis=1, keepdims=True)
        elif rule == "argmax":
            best = xp.argmax(values, axis=1, keepdims=True)
            p = (xp.arange(q.shape[1]) == best).astype(q.dtype)
        elif rule == "boltzmann":
            w = xp.exp((values - values.max(axis=1, keepdims=True)) / temperature)
            p = w / w.sum(axis=1, keepdims=True)
        elif rule == "elite":
            best = fourth(values)
            above, tied = values > best, values == best
            remaining = 4 - above.sum(axis=1, keepdims=True)
            share = remaining / tied.sum(axis=1, keepdims=True)
            p = (above + tied * share) / 4
        else:
            tied = values == values.max(axis=1, keepdims=True)
            p = tied / tied.sum(axis=1, keepdims=True)
            if rule == "epsilon":
                p = p * 0.9 + 0.1 * mask / mask.sum(axis=1, keepdims=True)
        value = xp.where(mask, p * (q if critic is None else critic), 0.0).sum(axis=1)
        return (value,) if values_only else (p, value)

    return compute
