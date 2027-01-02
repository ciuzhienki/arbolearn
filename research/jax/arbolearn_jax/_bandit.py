"""A one-transition horizon needs only root action counts and fixed returns."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, lax

from ._policy import _best, _Edges, _improve, _Noise, _top


class _Bandit(NamedTuple):
    count: Array
    q: Array
    noise: _Noise

    @classmethod
    def empty(cls, root):
        batch, actions = root.legal.shape
        return cls(
            jnp.zeros((batch, actions), jnp.int32),
            jnp.zeros((batch, actions, root.value.shape[1]), root.value.dtype),
            _Noise.empty(batch, root.value.dtype),
        )

    def edges(self, root, rows):
        return _Edges(
            root.legal,
            root.priors,
            self.count,
            self.q[rows, :, root.player],
            root.value[rows, root.player],
        )

    def visit(self, root, rows, action, step, active, expand):
        # At a horizon the return of this edge never changes. Only the first visit can supply a noise sample.
        observed = step.reward + step.discount[:, None] * step.child.value
        record = expand & step.child.legal.any(-1)
        if root.chance is not None:
            record &= ~root.chance
        values = jnp.where(expand[:, None], observed, self.q[rows, action])
        return _Bandit(
            self.count.at[rows, action].add(active.astype(jnp.int32)),
            self.q.at[rows, action].set(values),
            self.noise.observe(
                record, observed[rows, root.player], root.value[rows, root.player]
            ),
        )


def _finish_halving(
    state, root, rows, active, live, cuts, order, perturbation, transform, budget
):
    """Fast-forward complete rounds after the first pass over the shortlist.

    All survivors start a round tied. Between eliminations a complete round adds one visit to each, regardless of their order. No edge can reveal a different return at this horizon. Recompute the scores at every cut because their scale still depends on the visit count.
    """

    def fill(counts, mask, target):
        remaining = target - counts.sum(-1, dtype=jnp.int32)
        width = mask.sum(-1, dtype=jnp.int32)
        rounds = jnp.maximum(remaining, 0) // jnp.maximum(width, 1)
        return counts + jnp.where(mask & active[:, None], rounds[:, None], 0)

    def scores(counts, mask):
        edges = state._replace(count=counts).edges(root, rows)
        _, score = _improve(state, edges, transform, mask)
        return score + perturbation

    def eliminate(i, carry):
        counts, mask = carry
        target, width = cuts[:, i, 0], cuts[:, i, 1]
        counts = fill(counts, mask, target)
        survivors = _top(mask, scores(counts, mask), order, width)
        return counts, jnp.where((target >= 0)[:, None], survivors, mask)

    counts = state.count
    if cuts is not None:
        counts, live = lax.fori_loop(0, cuts.shape[1], eliminate, (counts, live))
    counts = fill(counts, live, budget)
    # The schedule narrows the last partial round to the remaining width. Only an initial pair with an odd budget can leave one extra visit.
    extra = active & (counts.sum(-1, dtype=jnp.int32) < budget)
    action = _best(scores(counts, live), live, root.priors)
    return state._replace(count=counts.at[rows, action].add(extra.astype(jnp.int32)))
