"""Check shapes and types while tracing, then normalize model predictions."""

import jax
import jax.numpy as jnp

from ._types import Prediction, Transition, _real_array


def _layout(name, current, original):
    if current.shape != original.shape or current.dtype != original.dtype:
        raise ValueError(
            f"child {name} must match root {name}, expected {original.shape} "
            f"{original.dtype}, got {current.shape} {current.dtype}"
        )


def _transition(root, child, reward, discount):
    """Check the recurrent output before merging the two prediction branches."""
    _real_array("reward", reward)
    _real_array("discount", discount)
    if reward.shape != root.value.shape or discount.shape != root.player.shape:
        raise ValueError("expected reward [B, P] and discount [B]")
    if (child.chance is None) != (root.chance is None):
        raise ValueError("supply chance flags at every step or omit them throughout")
    child = _normalize(child)
    _layout("legal", child.legal, root.legal)
    _layout("player", child.player, root.player)
    _layout("value", child.value, root.value)
    states, child_tree = jax.tree.flatten(child.state)
    originals, root_tree = jax.tree.flatten(root.state)
    if child_tree != root_tree:
        raise ValueError("child state must have the same structure as the root state")
    for i, pair in enumerate(zip(states, originals, strict=True)):
        _layout(f"state leaf {i}", *pair)
    return Transition(
        child, reward.astype(root.value.dtype), discount.astype(root.value.dtype)
    )


def _normalize(p: Prediction) -> Prediction:
    if getattr(p.legal, "ndim", None) != 2:
        raise ValueError("expected a legal mask of shape [B, A]")
    _real_array("priors", p.priors)
    _real_array("value", p.value)
    batch, actions = p.legal.shape
    if not batch or not actions or p.priors.shape != p.legal.shape:
        raise ValueError("expected nonempty, matching legal and prior matrices")
    if p.legal.dtype != jnp.bool_:
        raise TypeError("legal must be a boolean mask")
    if getattr(p.player, "shape", None) != (batch,) or not jnp.issubdtype(
        p.player.dtype, jnp.integer
    ):
        raise ValueError("expected one integer player per position")
    if p.value.ndim != 2 or p.value.shape[0] != batch or not p.value.shape[1]:
        raise ValueError("expected a nonempty value vector per position")
    if p.chance is not None and (
        getattr(p.chance, "shape", None) != (batch,) or p.chance.dtype != jnp.bool_
    ):
        raise ValueError("expected one boolean chance flag per position")
    if any(getattr(x, "shape", ())[:1] != (batch,) for x in jax.tree.leaves(p.state)):
        raise ValueError("every state array needs a leading batch dimension")
    # Accumulate in at least single precision, even with a half-precision model.
    dtype = jnp.result_type(p.value, jnp.float32)
    # Normalize before narrowing. Finite float64 weights can overflow float32.
    weight_dtype = jnp.result_type(p.priors, dtype)
    w = jnp.where(p.legal, jnp.maximum(p.priors, 0), 0).astype(weight_dtype)
    peak = w.max(-1, keepdims=True)
    # Keep ordinary weights intact and scale only rows at risk of overflow.
    w = w / jnp.where(peak > jnp.finfo(weight_dtype).max / (2 * actions), peak, 1)
    w = jnp.where(peak > 0, w, p.legal)
    total = w.sum(-1, keepdims=True)
    priors = w / jnp.where(total > 0, total, 1)
    return p._replace(value=p.value.astype(dtype), priors=priors.astype(dtype))


def _restrict(root: Prediction, exclude) -> Prediction:
    """Apply a caller's action exclusions once, after normalizing the full root."""
    if getattr(exclude, "shape", None) != root.legal.shape:
        raise ValueError("exclude must have the same shape [B, A] as root.legal")
    if exclude.dtype != jnp.bool_:
        raise TypeError("exclude must be a boolean mask")
    legal = root.legal & ~exclude
    kept = jnp.where(legal, root.priors, 0)
    mass = kept.sum(-1, keepdims=True)
    # PUCT uses the original prior mass for its bonus and first-play value. Rust uses a uniform fallback only if no mass survives.
    width = legal.sum(-1, keepdims=True).astype(kept.dtype)
    uniform = legal.astype(kept.dtype) / jnp.maximum(width, 1)
    priors = jnp.where(mass > 0, kept, uniform)
    if root.chance is not None:
        chance = root.chance[:, None]
        # Condition on the remaining outcomes. Impossible outcomes get no visits even if no positive outcome survives.
        changed = (exclude & (root.priors > 0)).any(-1, keepdims=True)
        probabilities = kept / jnp.where(changed & (mass > 0), mass, 1)
        priors = jnp.where(chance, probabilities, priors)
        legal &= ~chance | (mass > 0)
    return root._replace(legal=legal, priors=priors)
