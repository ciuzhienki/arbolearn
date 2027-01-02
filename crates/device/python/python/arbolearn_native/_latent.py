"""Reuse packed recurrent models across independent batches of real histories."""

from ._native import NativeLatent
from ._search import _backend, _host, _integer, _Search


def _history(row):
    steps = [
        (_integer("action", action), reward, _host(features))
        for action, reward, features in row.get("history", ())
    ]
    actions = [_integer("action", a) for a in _host(row["actions"])]
    return _host(row["initial"]), steps, actions


def _snapshot(weights):
    dims = tuple(_integer(k, weights[k]) for k in ("features", "hidden", "actions"))
    if min(dims) <= 0:
        raise ValueError("expected positive latent model dimensions")
    if not isinstance(weights["gated"], bool):
        raise TypeError("expected a boolean gated flag")
    data = weights["data"]
    # Keep list conversion and any custom tolist() on other types. Plain float32
    # arrays only need a byte snapshot, even when strided or non-native.
    if type(data).__module__ == "numpy":
        import numpy as np

        if (
            type(data) is np.ndarray
            and data.ndim == 1
            and data.dtype.kind == "f"
            and data.dtype.itemsize == 4
        ):
            packed = data.astype(np.float32, copy=False).tobytes()
            return (*dims, weights["gated"], None, packed)
    return (*dims, weights["gated"], _host(data), None)


class Latent(_Search):
    """Encode real histories once, then search a frozen single-agent model.

    Each row holds initial features, an optional history of (action, reward, next features) triples, and the currently legal action indices in actions. Each history begins at reset. An empty action set ends the episode. All slots are available in the imagined states. Use this only when the model supports that assumption. Every search starts from fresh trees.

    The weights mapping contains features, hidden, actions, gated, and data. The parameter order matches arbolearn::rl::latent::Weights. Initial encoding uses float32 on the CPU. Simulated dynamics use float64. tree_precision controls the search tree. Use "f64" (default), "f32" or "f32-compensated" to retain an extra rounding residual in single-precision backups. projection_limit bounds how many parent nodes per tree cache their shared matrix product. Set it to zero to disable the cache. On CPU, use schedule="tree" or "grouped" to control grouping of cached projections across independent trees. Auto groups wide packed layers. On CUDA, schedule="auto" selects a kernel by shape. Use "thread" or "warp" to measure the two assignments on the same workload.
    """

    __slots__ = ()

    def __init__(
        self,
        rows,
        *,
        weights,
        gamma,
        workers=1,
        cuda=None,
        schedule="auto",
        projection_limit=None,
        tree_precision="f64",
    ):
        network = LatentNetwork(
            weights=weights,
            gamma=gamma,
            workers=workers,
            cuda=cuda,
            schedule=schedule,
            projection_limit=projection_limit,
            tree_precision=tree_precision,
        )
        self._table = network.prepare(rows)._table

    @staticmethod
    def predict(rows, *, weights, workers=1):
        """Return (hidden state, value, probabilities) for each real history.

        The probabilities follow the supplied action order. A terminal row has zero value and empty probabilities.
        """
        workers, _ = _backend(workers, None)
        return NativeLatent.predict(
            [_history(r) for r in rows], _snapshot(weights), workers
        )


class LatentNetwork:
    """Pack frozen dynamics and prediction weights once for changing roots.

    Options have the same meaning as on Latent. CUDA keeps one device copy of
    the search layers. The host encoder always uses the same frozen weights.
    """

    __slots__ = ("_model",)

    def __init__(
        self,
        *,
        weights,
        gamma,
        workers=1,
        cuda=None,
        schedule="auto",
        projection_limit=None,
        tree_precision="f64",
    ):
        workers, cuda = _backend(workers, cuda)
        choices = (
            ("auto", "tree", "grouped") if cuda is None else ("auto", "thread", "warp")
        )
        if schedule not in choices:
            raise ValueError(f"expected one of {choices!r}")
        if projection_limit is not None:
            projection_limit = _integer("projection_limit", projection_limit)
            if projection_limit < 0:
                raise ValueError("projection_limit must be nonnegative")
        self._model = NativeLatent(
            _snapshot(weights),
            gamma,
            workers,
            cuda,
            None if schedule == "auto" else schedule,
            projection_limit,
            tree_precision,
        )

    def prepare(self, rows):
        """Encode histories as for Latent, keeping their states for advance()."""
        table, states = self._model.prepare([_history(r) for r in rows])
        return LatentBatch._wrap(self._model, table, states)


def _update(row):
    if ("initial" in row) == ("step" in row) or "history" in row:
        raise ValueError("supply either initial or step for each lane")
    actions = [_integer("action", a) for a in _host(row["actions"])]
    if "initial" in row:
        return _host(row["initial"]), None, actions
    action, reward, features = row["step"]
    return _host(features), (_integer("action", action), reward), actions


class LatentBatch(_Search):
    """An immutable set of real observations and search roots on one network."""

    __slots__ = ("_model", "_states")

    def __init__(self):
        raise TypeError("call LatentNetwork.prepare() to create a batch")

    @classmethod
    def _wrap(cls, model, table, states):
        batch = cls.__new__(cls)
        batch._model = model
        batch._table = table
        batch._states = states
        return batch

    def predictions(self):
        """Return (hidden state, value, probabilities) in the supplied action order."""
        return self._states.predictions()

    def advance(self, rows):
        """Return a fresh batch, incorporating one observation per lane.

        Each row supplies actions and either initial features to reset the lane
        or a step triple (played action, received reward, next features).
        The played action must be legal in the previous row. The original
        batch is unchanged, including after a failed update.
        """
        table, states = self._model.advance(self._states, [_update(r) for r in rows])
        return LatentBatch._wrap(self._model, table, states)
