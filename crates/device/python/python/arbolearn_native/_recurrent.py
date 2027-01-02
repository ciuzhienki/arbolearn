"""Python states and batched callbacks for the Rust tree driver."""

from collections.abc import Sequence
from numbers import Integral
from typing import NamedTuple

from ._native import NativeRecurrent


class Prediction(NamedTuple):
    """One model state. Use None for illegal slots and for every slot at a terminal."""

    state: object
    player: int
    value: Sequence[float]
    priors: Sequence[float | None]
    chance: bool = False


class Expansion(NamedTuple):
    """The original parent, one legal slot, and zero-based batch and visit indices."""

    state: object
    action: int
    row: int
    visit: int


class Transition(NamedTuple):
    """A model reply in the same player coordinates as its parent."""

    child: Prediction
    reward: Sequence[float]
    discount: float


def _encode(row, key):
    if not isinstance(row, Prediction):
        raise TypeError("expected a Prediction")
    if not isinstance(row.player, Integral) or isinstance(row.player, bool):
        raise TypeError("expected an integer player index")
    if row.player < 0:
        raise ValueError("expected a nonnegative player index")
    if not isinstance(row.chance, bool):
        raise TypeError("expected a boolean chance flag")
    index = 0
    if key is not None and any(p is not None for p in row.priors):
        index = key(row.state)
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise TypeError("expected an integer state key")
        index = int(index)
        if not 0 <= index < 2**64:
            raise ValueError("expected an unsigned 64-bit state key")
    return (row.state, index), int(row.player), row.value, row.priors, row.chance


def _reply(t, key):
    if not isinstance(t, Transition):
        raise TypeError("expected one Transition per requested edge")
    return _encode(t.child, key), t.reward, t.discount


def _recurrent(initial, expand, chance, key, workers, batch_limit=None):
    if key is not None and not callable(key):
        raise TypeError("expected a callable state key")
    if not callable(expand):
        raise TypeError("expected a callable expansion function")
    if not isinstance(chance, bool):
        raise TypeError("expected a boolean chance flag")

    def predict(rows):
        return [_reply(t, key) for t in expand([Expansion(*row) for row in rows])]

    return NativeRecurrent(
        [_encode(row, key) for row in initial],
        predict,
        chance,
        key is not None,
        workers,
        batch_limit,
    )
