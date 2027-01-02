"""Snapshot dense numeric model columns without constructing a Python object for each edge."""

from ._returns import _pack, _slots
from ._search import _host, _Search


def _values(values, shape):
    if hasattr(values, "__array__"):
        import numpy as np

        values = np.asarray(values)
        if values.dtype.kind not in "iuf":
            raise TypeError("expected a real numeric value matrix")
    return _pack(values, shape)


class _FiniteTable(_Search):
    """Prediction updates shared by both precisions. Subclasses wrap the new native table."""

    __slots__ = ()

    def with_values(self, value):
        """Return a new finite table with final values of shape [states, players].

        Include chance predictions and terminal payoffs. The new model shares transitions, priors, masks, and rewards with this one. It keeps the same precision and workers or CUDA device. Supply values after any transformations. This call does not recompute lookahead priors or center rewards.
        """
        shape = self._table.value_shape
        return self._wrap(self._table.with_values(_values(value, shape)))

    def with_predictions(self, value, priors=None, *, logits=None):
        """Replace values and the decision policy on the same CPU or CUDA model.

        Supply final value[states, players] including afterstates and terminals.
        Supply exactly one of priors or logits, shaped [states, actions].
        Only legal decision slots are read. Weights must be finite and nonnegative.
        Legal logits can be finite or negative infinity. Zero total weight gives uniform priors. Chance probabilities, masks, rewards, and discounts stay fixed.
        """
        if (priors is None) == (logits is None):
            raise ValueError("supply exactly one of priors or logits")
        shape = self._table.value_shape
        head = priors if logits is None else logits
        return self._wrap(
            self._table.with_values(
                _values(value, shape),
                _values(head, (shape[0], self._table.width)),
                logits is not None,
            )
        )


def _column_data(player, value, legal, priors, child, reward, discount, chance):
    data = {
        "player": player,
        "value": value,
        "legal": legal,
        "priors": priors,
        "child": child,
        "reward": reward,
        "discount": discount,
    }
    if chance is not None:
        data["chance"] = chance
    return data


def _column_rows(data):
    rows = zip(*map(_host, data.values()), strict=True)
    return (dict(zip(data, row, strict=True)) for row in rows)


def _table_columns(data):
    result = _column_buffers(data, single=False)
    return None if result is None else result[1]


def _column_buffers(data, *, single):
    # Preserve custom list conversion for other array libraries and subclasses.
    if type(data["value"]).__module__ != "numpy":
        return None
    import numpy as np

    if any(type(x) is not np.ndarray for x in data.values()):
        return None
    if any(data[k].dtype.kind not in "iu" for k in ("player", "child")):
        return None
    real = ("value", "priors", "reward", "discount")
    for key in real:
        dtype = data[key].dtype
        if dtype.kind not in "iuf" or dtype.itemsize > 8:
            return None

    # Preserve wider and mixed inputs until Rust has normalized each row.
    # Never narrow raw probabilities, even for a single-precision table.
    compact = single and all(
        data[k].dtype.kind == "f" and data[k].dtype.itemsize <= 4 for k in real
    )

    def numbers(array, shape):
        if not compact:
            return _pack(array, shape)
        if array.shape != shape:
            raise ValueError(f"expected a matrix of shape {shape}")
        return np.asarray(array, dtype=np.float32).tobytes(order="C")

    value, legal, child = data["value"], data["legal"], data["child"]
    if value.ndim != 2 or legal.ndim != 2 or not value.size or not legal.size:
        raise ValueError("expected nonempty value and legal matrices")
    rows, players = value.shape
    slots = rows, legal.shape[1]
    mask = _slots(legal, slots, mask=True)
    if child.shape != slots:
        raise ValueError(f"expected child indices of shape {slots}")
    # A signed 32-bit sentinel already has the high bit set. Rust ignores it under a mask and rejects it on a live edge because state counts fit in signed 32 bits. Only wide integer columns need masking before narrowing.
    signed = child.dtype.kind == "i" and child.dtype.itemsize <= 4
    if child.dtype.itemsize > 4:
        child = np.where(legal, child, 0)
    return compact, (
        _slots(data["player"], (rows,)),
        _slots(data.get("chance"), (rows,), mask=True),
        numbers(value, value.shape),
        mask,
        numbers(data["priors"], slots),
        _slots(child, slots, signed=signed),
        numbers(data["reward"], (*slots, players)),
        numbers(data["discount"], slots),
    )
