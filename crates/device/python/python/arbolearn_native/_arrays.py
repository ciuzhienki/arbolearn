"""Vectorized expansion for numeric simulator and network states."""

from typing import TYPE_CHECKING, NamedTuple

from ._native import NativeRecurrent
from ._returns import _slots
from ._states import _states

if TYPE_CHECKING:
    from numpy import ndarray


class ArrayExpansion(NamedTuple):
    """Read-only numeric states and three vectors of unsigned 32-bit indices."""

    state: object
    action: "ndarray"
    row: "ndarray"
    visit: "ndarray"


class ArrayPrediction(NamedTuple):
    """One row per prediction. Legal and chance flags must be Boolean."""

    state: object
    player: "ndarray"
    value: "ndarray"
    legal: "ndarray"
    priors: "ndarray"
    chance: "ndarray | None" = None

    @classmethod
    def from_logits(cls, state, player, value, legal, logits, chance=None):
        """Scale the legal logits relative to their row maximum. Negative infinity gives a legal slot zero weight."""
        import numpy as np

        mask, scores = np.asarray(legal), np.asarray(logits)
        if mask.dtype.kind != "b":
            raise TypeError("expected a boolean legal mask")
        if scores.dtype.kind not in "iuf":
            raise TypeError("expected real logits")
        if mask.ndim != 2 or not mask.size or scores.shape != mask.shape:
            raise ValueError(
                "expected logits and mask of the same nonempty matrix shape"
            )
        with np.errstate(over="ignore", under="ignore"):
            scores = np.where(mask, scores.astype(np.float64, copy=False), -np.inf)
            peak = scores.max(axis=1, keepdims=True)
            if np.any(np.isnan(peak) | np.isposinf(peak)):
                raise ValueError("expected finite legal logits or negative infinity")
            weights = np.exp(scores - np.where(np.isfinite(peak), peak, 0.0))
        return cls(state, player, value, mask, weights, chance)


class ArrayTransition(NamedTuple):
    """A batch of predictions, rewards in fixed player order, and discounts."""

    child: ArrayPrediction
    reward: "ndarray"
    discount: "ndarray"


def _columns(initial, expand, chance, cache, workers, structured, batch_limit=None):
    import numpy as np

    if not callable(expand):
        raise TypeError("expected a callable expansion function")
    if not isinstance(chance, bool) or not isinstance(cache, bool):
        raise TypeError("expected boolean chance and cache flags")
    if not isinstance(initial, ArrayPrediction):
        raise TypeError("expected an ArrayPrediction")
    n, stride, pack, unpack = _states(initial.state, cache, structured)

    def width(x):
        a = np.asarray(x)
        if a.ndim != 2 or a.shape[0] != n or not a.shape[1]:
            raise ValueError("expected a nonempty matrix with one row per state")
        return a.shape[1]

    players, actions = width(initial.value), width(initial.legal)

    def real(x, shape):
        a = np.asarray(x)
        if a.dtype.kind not in "iuf":
            raise TypeError("expected a real numeric column")
        if a.shape != shape:
            raise ValueError(f"expected shape {shape}")
        return np.asarray(a, dtype=np.float64).tobytes()

    def flags(x, shape):
        a = np.asarray(x)
        if a.dtype.kind != "b":
            raise TypeError("expected a boolean column")
        if a.shape != shape:
            raise ValueError(f"expected shape {shape}")
        return a.tobytes()

    def encode(node, count):
        if not isinstance(node, ArrayPrediction):
            raise TypeError("expected an ArrayPrediction")
        return (
            pack(node.state, count),
            _slots(np.asarray(node.player), (count,)),
            real(node.value, (count, players)),
            flags(node.legal, (count, actions)),
            real(node.priors, (count, actions)),
            None if node.chance is None else flags(node.chance, (count,)),
        )

    def predict(raw, meta):
        action, row, visit = np.frombuffer(meta, dtype=np.uint32).reshape(3, -1)
        count = len(action)
        states = unpack(raw, count)
        reply = expand(ArrayExpansion(states, action, row, visit))
        if not isinstance(reply, ArrayTransition):
            raise TypeError("expected an ArrayTransition")
        return (
            encode(reply.child, count),
            real(reply.reward, (count, players)),
            real(reply.discount, (count,)),
        )

    return NativeRecurrent.from_columns(
        (n, stride, players, actions),
        encode(initial, n),
        predict,
        chance,
        cache,
        workers,
        batch_limit,
    )
