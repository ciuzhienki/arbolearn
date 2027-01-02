"""Public input and output pytrees."""

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array


def _real_array(name, array):
    if not hasattr(array, "dtype") or not (
        array.dtype == jnp.bool_
        or jnp.issubdtype(array.dtype, jnp.integer)
        or jnp.issubdtype(array.dtype, jnp.floating)
    ):
        raise TypeError(f"{name} must be a real array")


class Prediction(NamedTuple):
    """Batch B, action slots A, players P. An empty legal mask denotes a terminal."""

    state: Any  # Pytree of arrays with leading dimension B.
    player: Array  # [B] integer coordinates in [0, P), including at terminals.
    value: Array  # [B, P] in fixed player coordinates.
    legal: Array  # [B, A] boolean.
    priors: Array  # [B, A] weights in the order of the action slots.
    chance: Array | None = None  # Optional [B] boolean, with outcome weights in priors.

    @classmethod
    def from_logits(cls, state, player, value, legal, logits, chance=None):
        """Convert model logits to weights without letting illegal slots set the scale."""
        _real_array("logits", logits)
        if getattr(legal, "ndim", None) != 2 or 0 in legal.shape:
            raise ValueError("expected a nonempty legal mask of shape [B, A]")
        if legal.dtype != jnp.bool_:
            raise TypeError("legal must be a boolean mask")
        if logits.shape != legal.shape:
            raise ValueError("expected logits and mask with the same shape")
        logits = jnp.where(
            legal, logits.astype(jnp.result_type(logits, jnp.float32)), -jnp.inf
        )
        peak = logits.max(-1, keepdims=True)
        # All -inf is a zero-weight row. Search supplies its uniform fallback.
        weights = jnp.exp(logits - jnp.where(jnp.isfinite(peak), peak, 0))
        return cls(state, player, value, legal, weights, chance)


class Transition(NamedTuple):
    child: Prediction
    reward: Array  # [B, P]
    discount: Array  # [B]


class Result(NamedTuple):
    action: Array  # [B], -1 for chance or no available action.
    visits: Array  # [B, A]
    value: Array  # [B, P]
    improved: Array  # [B, A]
    policy_value: Array  # [B, P] training target under improved, in utility units.
    qvalues: Array  # [B, A, P] with zeros for illegal and excluded slots.
