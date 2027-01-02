"""Independent time-major NumPy recurrences for the tree and trajectory benchmarks."""

from contextlib import contextmanager

import numpy as np

GAMMA = 0.97
DECAY = 0.85


@contextmanager
def reference(native_only, *, rlax=True, cuda=...):
    if native_only:
        print("Rust with NumPy checks, f64, milliseconds", flush=True)
        yield None
        return
    from . import jax_reference

    with jax_reference.device_context(rlax, cuda):
        yield jax_reference


def action_returns(rewards, discounts, following, q, target, behavior=None):
    """Tree Backup or Retrace. The final step has no subsequent action."""
    weights = target if behavior is None else np.minimum(1.0, target / behavior)
    result = np.empty_like(rewards)
    for t in reversed(range(len(result))):
        value = following[t]
        if t + 1 < len(result):
            value = value + DECAY * weights[t] * (result[t + 1] - q[t])
        result[t] = rewards[t] + GAMMA * discounts[t] * value
    return result


def state_inputs(steps, lanes, continuous, *, seed=21423):
    """Use independent cuts (bootstrap) and terminals (no bootstrap)."""
    rng = np.random.default_rng(seed)
    shape = (steps, lanes)
    rewards = rng.normal(size=shape)
    values = rng.normal(size=shape)
    following = np.roll(values, -1, axis=0)
    target, behavior = rng.uniform(0.01, 1, size=(2, *shape))
    discounts = np.ones(shape)
    cuts = np.zeros(shape, dtype=np.bool_)
    if not continuous:
        discounts[rng.random(shape) < 0.025] = 0
        cuts[:] = rng.random(shape) < 0.025
    cuts[-1] = True
    following[cuts] = rng.normal(size=cuts.sum())
    return rewards, discounts, values, following, target, behavior, cuts


def state_returns(
    rewards, discounts, values, following, target, behavior, cuts, *, centered
):
    """Unit-clipped V-trace for scalar or vector utilities. Unit ratios give GAE."""
    rho = np.minimum(1.0, target / behavior)
    if values.ndim == discounts.ndim + 1:
        rho, discounts, cuts = rho[..., None], discounts[..., None], cuts[..., None]
    d = GAMMA * discounts
    residual = rho * (rewards + d * following - values)
    for t in reversed(range(len(values) - 1)):
        residual[t] += np.where(cuts[t], 0.0, DECAY * d[t] * rho[t] * residual[t + 1])
    return residual if centered else values + residual


def decisions(policy, value, trajectory, *, centered):
    r, d, actions, behavior, ids, cuts, bootstrap = trajectory
    values = value[ids]
    stop = cuts if cuts.ndim == values.ndim else cuts[..., None]
    following = np.where(stop, bootstrap, np.roll(values, -1, axis=0))
    return state_returns(
        r, d, values, following, policy[ids, actions], behavior, cuts, centered=centered
    )


def roots(source, *, centered):
    q, mask, r, d, ids, slots, behavior, *boundary = source
    scores = np.where(mask, q / 0.25, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = weights / weights.sum(axis=1, keepdims=True)
    values = (p * q).sum(axis=1)
    if ids is None:
        ids = np.arange(q.shape[0]).reshape(r.shape)
    if boundary:
        return decisions(
            p, values, (r, d, slots, behavior, ids, *boundary), centered=centered
        )
    index = ids[:-1], np.maximum(0, slots)
    return action_returns(
        r, d, values[ids], q[index], np.where(slots >= 0, p[index], 0.0), behavior
    )


class Agreement:
    """Verify complete trace arrays with one scratch buffer across timed calls."""

    def __init__(self, expected, *, atol=2e-12):
        self.expected = np.asarray(expected)
        self.scratch = np.empty_like(self.expected)
        self.max_error = 0.0
        self.atol = atol

    def __call__(self, actual):
        if actual.shape != self.expected.shape:
            raise AssertionError((self.expected.shape, actual.shape))
        np.subtract(np.asarray(actual), self.expected, out=self.scratch)
        np.abs(self.scratch, out=self.scratch)
        delta = float(self.scratch.max())
        if not delta <= self.atol:
            raise AssertionError(delta)
        self.max_error = max(self.max_error, delta)


def state_pairs(shapes, *, continuous):
    """Count on- and off-policy calls at each shape, returning all results to the host."""
    endpoints = [("host", "host"), ("ready", "ready"), ("ready", "edges")]
    if continuous:
        endpoints.append(("path", "path"))
    return {
        ("native_" + left, algorithm + "_" + right): 2 * shapes
        for left, right in endpoints
        for algorithm in ("serial", "prefix")
    }
