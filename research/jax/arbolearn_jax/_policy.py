"""One visit per tree through the same allocation rules as the Rust search."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, lax


class _Edges(NamedTuple):
    legal: Array
    prior: Array
    visits: Array
    q: Array
    evaluation: Array


def _action_sum(values):
    """Keep long f32 reductions accurate even on scalar CPU backends."""
    # The CPU compiler can sum across actions from left to right for
    # vector returns. Bound the number of terms per sum independently
    # of the number of players. Static shapes fix all stages at trace time.
    if values.dtype == jnp.float32:
        while values.shape[1] > 16:
            rows, width, *tail = values.shape
            pad = -width % 8
            if pad:
                values = jnp.pad(values, [(0, 0), (0, pad), *[(0, 0)] * len(tail)])
            values = values.reshape(rows, 8, (width + pad) // 8, *tail).sum(1)
    return values.sum(1)


def _mixed(evaluation, q, visits, weights):
    """Blend one prediction with n visits, weighting visited Q by prior or count."""
    weights = jnp.where(visits > 0, weights, 0)
    mass = _action_sum(weights)[:, None]
    n = visits.sum(-1, keepdims=True).astype(q.dtype)
    # Center before averaging. Rounding a constant Q by one unit in the last place can break a tie after scaling by the inverse noise or range.
    # Quarter both endpoints. Even opposite extremes leave room for the sum of the rounded fractions to exceed one slightly. Bound the convex blend before restoring the original units.
    fractions = weights.astype(q.dtype) / jnp.where(mass > 0, mass, 1)
    origin = evaluation * 0.25
    offsets = q * 0.25 - origin[:, None, :]
    offset = _action_sum(offsets * fractions[:, :, None])
    bound = jnp.finfo(q.dtype).max * 0.25
    return jnp.clip(origin + offset * (n / (1 + n)), -bound, bound) * 4


class _Noise(NamedTuple):
    """Sum of squared prediction differences, using smaller units for large rows."""

    total: Array
    samples: Array
    units: Array

    @classmethod
    def empty(cls, batch, dtype):
        return cls(
            jnp.zeros(batch, dtype), jnp.zeros(batch, jnp.int32), jnp.ones(batch, dtype)
        )

    def observe(self, record, child, parent):
        # With at most 2^31 samples, keep each difference below 2^(E/2 - 17), where 2^E is just outside the float range. A single change of units also covers opposite extremes.
        half = int(jnp.finfo(self.total.dtype).maxexp) // 2
        threshold = 2.0 ** (half - 17)
        reduction = 2.0 ** (-half - 18)
        switch = record & (self.units == 1) & (jnp.abs(child - parent) > threshold)
        factor = jnp.where(switch, jnp.asarray(reduction, self.total.dtype), 1)
        units = self.units * factor
        # Keep the multiplications separate. The square of the factor can underflow.
        previous = (self.total * factor) * factor
        delta = child * units - parent * units
        total = previous + jnp.where(record, delta * delta, 0)
        return _Noise(total, self.samples + record.astype(jnp.int32), units)

    def scale(self, most):
        n = jnp.maximum(self.samples, 1).astype(self.total.dtype)
        sigma = jnp.sqrt(self.total / (2 * n))
        return jnp.sqrt(most) / jnp.maximum(sigma, 1e-8 * self.units)


def _rank_tied(tree, edges, tied, log_prior):
    """Standardized scores for positive-prior survivors tied on visits.

    If tied at zero, all their missing Q values would get the same completion. The zero slot has the same relative differences. Otherwise all Q values in the tie are known. The scale still includes every visited action.
    """
    most = edges.visits.max(-1).astype(edges.q.dtype)
    scale = tree.noise.scale(most)
    values = edges.q * tree.noise.units[:, None]
    top = jnp.where(tied, values, -jnp.inf).max(-1, keepdims=True)
    relative = jnp.where(tied, values - top, 0)
    return jnp.where(tied, relative * scale[:, None] + log_prior, -jnp.inf)


def _improve(tree, edges, transform, rank=None):
    # Same completion and value transforms as search/_route/_values.rs.
    legal, prior, visits, q, evaluation = edges
    mixed = _mixed(evaluation[:, None], q[:, :, None], visits, prior)
    completed = jnp.where(visits > 0, q, mixed)
    most = visits.max(-1).astype(q.dtype)
    if transform == "standardized":
        completed = completed * tree.noise.units[:, None]
        scale = tree.noise.scale(most)
    else:
        # The range includes legal actions with zero prior, but never padding.
        low = jnp.where(legal, completed, jnp.inf).min(-1)
        high = jnp.where(legal, completed, -jnp.inf).max(-1)
        # The legal endpoints can be finite even when their span overflows.
        factor = jnp.where(jnp.isfinite(high - low), 1.0, 0.5).astype(q.dtype)
        completed = completed * factor[:, None]
        span = jnp.maximum(high * factor - low * factor, 1e-8)
        scale = (50.0 + most) * 0.1 / span
    positive = legal & (prior > 0)

    def relative(mask):
        top = jnp.where(mask, completed, -jnp.inf).max(-1, keepdims=True)
        return jnp.where(mask, completed - top, 0) * scale[:, None]

    weight = prior * jnp.exp(relative(positive))
    z = _action_sum(weight)[:, None]
    policy = weight / jnp.where(z > 0, z, 1)
    # The policy covers all positive priors. Only the competing actions set the reference for ranking, so an optimistic outsider cannot round away the differences between their log priors and draws.
    eligible = positive if rank is None else positive & rank
    log_prior = jnp.log(jnp.where(eligible, prior, 1))
    score = jnp.where(eligible, relative(eligible) + log_prior, -jnp.inf)
    return policy, score


def _best(scores, eligible, prior):
    # Ties follow decreasing prior, then the original action order.
    high = jnp.where(eligible, scores, -jnp.inf).max(-1, keepdims=True)
    tied = eligible & (scores == high)
    return jnp.argmax(jnp.where(tied, prior, -1), axis=-1).astype(jnp.int32)


def _outcome(edges):
    # Nature tracks probability deficits independently of the decision rule.
    target = edges.prior * (1 + edges.visits.sum(-1, keepdims=True))
    return _best(target - edges.visits, edges.prior > 0, edges.prior)


def _select(tree, edges, rule, c, fpu, transform):
    legal, prior, visits, q, evaluation = edges
    count = 1 + visits.sum(-1)
    if rule == "tracking":
        policy, _ = _improve(tree, edges, transform)
        score = policy * count[:, None] - visits
    elif rule == "uct":
        factor = c * jnp.sqrt(jnp.log(count.astype(q.dtype)))
        bonus = factor[:, None] / jnp.sqrt(jnp.maximum(visits, 1).astype(q.dtype))
        score = jnp.where(visits == 0, jnp.inf, q + bonus)
    else:
        value = _mixed(evaluation[:, None], q[:, :, None], visits, visits)[:, 0]
        mass = jnp.where(visits > 0, prior, 0).sum(-1)
        first = value - fpu * jnp.sqrt(mass)
        factor = c * jnp.sqrt(count.astype(q.dtype))
        score = jnp.where(visits > 0, q, first[:, None]) + factor[:, None] * prior / (
            1 + visits
        )
    return _best(score, legal, prior)


def _candidate_limit(budget):
    """Largest m with m * ceil(log2 m) <= budget, keeping at least one."""
    width = 1
    for levels in range(1, budget.bit_length() + 1):
        affordable = budget // levels
        if affordable <= width:
            break
        width = min(affordable, 1 << levels)
    return width


def _eliminations(size, budget):
    """Only record visits that reduce the survivor set, as (visit, new width)."""
    if size <= 2 or size >= budget:
        return []
    levels = (size - 1).bit_length()
    cuts = []
    used = 0
    while used < budget:
        left = budget - used
        rounds = left if size == 2 else max(1, budget // (levels * size))
        full = min(rounds, left // size)
        used += full * size
        if used == budget:
            break
        if full < rounds:
            if full:
                cuts.append((used, budget - used))
            break
        size = max(2, size // 2)
        # A final partial round selects directly from the previous survivors.
        cuts.append((used, min(size, budget - used)))
    return cuts


def _schedule(size, limit, budget):
    """At most logarithmically many cuts per row, independent of the visit count."""
    last = min(limit, budget)
    rows = [_eliminations(m, budget) for m in range(last + 1)]
    length = max(map(len, rows))
    if not length:
        return None
    table = jnp.asarray(
        [row + [(-1, limit)] * (length - len(row)) for row in rows], jnp.int32
    )
    return table[jnp.minimum(size, last)]


def _row_limits(counts, batch, budget):
    """Clip in the input type before converting to the device's visit counters."""
    if (
        not hasattr(counts, "shape")
        or counts.shape != (batch,)
        or not jnp.issubdtype(counts.dtype, jnp.integer)
    ):
        raise ValueError("row_budgets must be one integer per position")
    upper = min(budget, jnp.iinfo(counts.dtype).max)
    return jnp.clip(counts, 0, upper).astype(jnp.int32)


def _row_candidates(budgets, limit):
    """For each possible number of levels, find the widest affordable shortlist."""
    width = jnp.ones_like(budgets)
    for levels in range(1, (limit - 1).bit_length() + 1):
        candidate = jnp.minimum(budgets // levels, min(1 << levels, limit))
        width = jnp.maximum(width, candidate)
    return width


def _row_schedule(size, limit, budget, budgets):
    """Compute elimination points for a different visit budget in each row."""
    last = min(limit, budget - 1)
    if last <= 2:
        return None
    size = size.astype(jnp.int32)
    levels = jnp.maximum(1, 32 - lax.clz(jnp.maximum(size - 1, 0)))
    eligible = (size > 2) & (size < budgets)

    def phase(carry, _):
        width, used, live = carry
        left = budgets - used
        # Divide in two steps so the product of the width and levels cannot overflow.
        rounds = jnp.maximum(1, (budgets // levels) // width)
        rounds = jnp.where(width == 2, left, rounds)
        full = jnp.minimum(rounds, left // width)
        used = used + full * width
        remaining = budgets - used
        partial = full < rounds
        survivors = jnp.where(
            partial, remaining, jnp.minimum(jnp.maximum(2, width // 2), remaining)
        )
        cut = live & (full > 0) & (remaining > 0)
        record = jnp.stack(
            [jnp.where(cut, used, -1), jnp.where(cut, survivors, limit)], axis=1
        )
        return (jnp.maximum(survivors, 1), used, cut & ~partial), record

    start = jnp.maximum(size, 1), jnp.zeros_like(size), eligible
    _, cuts = lax.scan(phase, start, None, length=(last - 1).bit_length())
    return jnp.swapaxes(cuts, 0, 1)


def _top(mask, scores, order, width):
    # Stable sorting keeps prior order for tied scores and action order for tied priors.
    ranked = jnp.take_along_axis(jnp.where(mask, scores, -jnp.inf), order, axis=1)
    order = jnp.take_along_axis(order, jnp.argsort(-ranked, stable=True), axis=1)
    # A masked slot and an eligible action can both score negative infinity. Count only eligible slots, or a cut in one row can drop an untied candidate in another.
    eligible = jnp.take_along_axis(mask, order, axis=1)
    selected = jnp.cumsum(eligible, axis=1, dtype=jnp.int32) <= width[:, None]
    return _scatter_mask(mask, order, selected)


def _prefix(mask, order, width):
    # A prior sort places every positive weight before the first ineligible slot.
    return _scatter_mask(mask, order, jnp.arange(mask.shape[1]) < width[:, None])


def _scatter_mask(mask, order, selected):
    rows = jnp.arange(mask.shape[0])[:, None]
    return mask & jnp.zeros_like(mask).at[rows, order].set(selected)
