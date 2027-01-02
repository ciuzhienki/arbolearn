"""Batched tree search on finite and recurrent models. No JAX or NumPy runtime required."""

from ._arrays import ArrayExpansion, ArrayPrediction, ArrayTransition, _columns
from ._decisions import (
    ActionSteps,
    CudaTargets,
    DecisionBatch,
    DecisionSteps,
    PreparedRoots,
)
from ._latent import Latent, LatentBatch, LatentNetwork
from ._native import (
    NativeMlp,
    NativeTable,
    cuda_count,
    release_root_staging,
    release_workers,
)
from ._recurrent import Expansion, Prediction, Transition, _recurrent
from ._returns import AdvantageBatch, TraceBatch, gae, off_policy_returns, vtrace
from ._rules import RootRule
from ._search import (
    ArrayResult,
    Forest,
    Result,
    TreeRule,
    _backend,
    _host,
    _integer,
    _Search,
)
from ._table import (
    _column_buffers,
    _column_data,
    _column_rows,
    _FiniteTable,
    _table_columns,
)
from ._targets import (
    RootBatch,
    RootTargets,
    VectorTargets,
    root_targets,
    root_values,
)

__all__ = [
    "ActionSteps",
    "AdvantageBatch",
    "Affine",
    "ArrayExpansion",
    "ArrayPrediction",
    "ArrayResult",
    "ArrayTransition",
    "CudaTargets",
    "DecisionBatch",
    "DecisionSteps",
    "Expansion",
    "F32Table",
    "Forest",
    "Latent",
    "LatentBatch",
    "LatentNetwork",
    "Mlp",
    "Prediction",
    "PreparedRoots",
    "Recurrent",
    "Result",
    "RootBatch",
    "RootRule",
    "RootTargets",
    "Table",
    "TraceBatch",
    "Transition",
    "TreeRule",
    "VectorTargets",
    "cuda_count",
    "gae",
    "off_policy_returns",
    "release_root_staging",
    "release_workers",
    "root_targets",
    "root_values",
    "vtrace",
]


def _node(row):
    player = _integer("player", row["player"])
    value = _host(row["value"])
    chance = _host(row.get("chance", False))
    if not isinstance(chance, bool):
        raise TypeError("expected a boolean chance flag")
    slots = zip(
        _host(row["legal"]),
        _host(row["priors"]),
        _host(row["child"]),
        _host(row["reward"]),
        _host(row["discount"]),
        strict=True,
    )
    edges = []
    for legal, prior, child, reward, discount in slots:
        if not isinstance(legal, bool):
            raise TypeError("expected a boolean action mask")
        if len(reward) != len(value):
            raise ValueError("expected one reward per player")
        edges.append(
            (prior, _integer("child", child), reward, discount) if legal else None
        )
    return player, chance, value, edges


def _network(states, outputs_per_state, features, weights):
    if features is None and weights is None:
        return None
    if features is None or weights is None or not states:
        raise ValueError("supply features and weights together with a nonempty table")
    inputs, parameters = _parameters(outputs_per_state, weights)
    columns = _host(features)
    if len(columns) != states or any(len(x) != inputs for x in columns):
        raise ValueError("incompatible network, state features or action slots")
    return columns, parameters


def _parameters(outputs_per_state, weights):
    inputs = _integer("inputs", weights["inputs"])
    hidden = _integer("hidden", weights["hidden"])
    outputs = _integer("outputs", weights["outputs"])
    parameters = _host(weights["data"])
    if (
        min(inputs, hidden, outputs) <= 0
        or outputs != outputs_per_state
        or len(parameters) != hidden * (inputs + 1 + outputs) + outputs
    ):
        raise ValueError("incompatible network, state features or action slots")
    return inputs, parameters


class Mlp:
    """Frozen Burn actor and critic for batched Python callbacks, evaluated on the CPU.

    Supply the same weights mapping as Table. Rust owns a copy for the lifetime of this predictor. No tensor library or array package is needed.
    """

    __slots__ = ("_model",)

    def __init__(self, weights, *, actions, players):
        actions = _integer("actions", actions)
        players = _integer("players", players)
        if min(actions, players) < 1:
            raise ValueError("expected positive action and player counts")
        inputs, parameters = _parameters(actions + players, weights)
        self._model = NativeMlp(inputs, actions, players, parameters)

    def predict(self, rows):
        """Convert (state, player, features, legal) rows to Prediction objects.

        Supply live decisions only. Masks contain one boolean per action.
        Preserve terminal payoffs and chance laws in the calling model.
        """
        states, batch = [], []
        for state, player, features, legal in rows:
            player = _integer("player", player)
            if player < 0:
                raise ValueError("expected a nonnegative player index")
            mask = _host(legal)
            if any(type(on) is not bool for on in mask):
                raise TypeError("expected a boolean action mask")
            states.append(state)
            batch.append((player, _host(features), mask))
        return [
            Prediction(state, row[0], value, priors)
            for state, row, (value, priors) in zip(
                states, batch, self._model.predict(batch), strict=True
            )
        ]


class Affine(_Search):
    """Search a single-agent model with a matrix per action on CPU or CUDA.

    On CUDA use schedule="thread" (default) for one thread per tree or
    "warp" to divide wide output layers across 32 lanes. Both sum each
    column in input order. On CPU use "inline" to process one tree at
    a time or "batch" to share a matrix across requests for one action.
    Leaving the schedule unset enables automatic selection on AArch64.

    Supply initial states [rows, D], transitions [A, D+1, D+1], and effective discounts [A]. Multiply [state..., 1] on the left of the chosen matrix to get [next_state..., reward]. A zero discount ends the path after paying the reward. All actions are available at live nodes.

    The optional head [D+1, A+1] maps the same input to [logits..., value]. By default the prior is uniform and the value is zero. All matrices include the bias in the last row. The model uses float64. Set tree_precision to "f32" for a single-precision tree or "f32-compensated" to also keep backup residuals. The default is "f64".
    """

    __slots__ = ()

    def __init__(
        self,
        initial,
        transitions,
        discounts,
        head=None,
        *,
        workers=1,
        cuda=None,
        tree_precision="f64",
        schedule=None,
    ):
        workers, cuda = _backend(workers, cuda)
        choices = ("inline", "batch") if cuda is None else ("thread", "warp")
        if schedule is not None and schedule not in choices:
            raise ValueError(f"expected an affine schedule in {choices}")
        self._table = NativeTable.affine(
            _host(initial),
            _host(transitions),
            _host(discounts),
            workers,
            cuda,
            _host(head),
            tree_precision,
            schedule == "warp",
            schedule == "batch" if cuda is None and schedule is not None else None,
        )


def _batch_limit(batch_limit):
    if batch_limit is None:
        return None
    limit = _integer("batch_limit", batch_limit)
    if limit < 1:
        raise ValueError("batch_limit must be positive")
    return limit


class Recurrent(_Search):
    """Search with opaque Python state and a batched expansion callback.

    Supply a sequence of Prediction objects. Their positions are the state indices for search. Trees run on the CPU. The callback can use any model. For each nonempty list of Expansion objects, return the same number of Transition objects in order. The next batch can be smaller. The search caches an expanded edge, so use explicit chance nodes for random outcomes.

    Treat all states as immutable, including parents shared between roots. Store player values and rewards in fixed coordinates. Keep the widths constant. Set chance=True for models producing chance nodes below a decision root. A legal slot has a nonnegative prior. Use None for a missing slot and all None for a terminal.

    With key=callable, predict each distinct (key(state), action) only once per search, across all trees. The key returns an unsigned 64-bit ID for each live state. Terminals need no key. Use collision-free IDs. Equal IDs must have identical dynamics, independent of row, visit, and randomness. Visit counts and backups remain separate in every tree.

    Set workers=N to use up to N CPU threads for tree work. The caller retains the state objects and runs each callback in batch order.

    Set batch_limit=N to send at most N new edges per callback. Each visit merges requests across workers and removes cache hits before splitting them in row order. Keep predictions independent of callback boundaries. The separate cuda_batch_limit option controls trees per CUDA workspace.
    """

    __slots__ = ()

    def __init__(
        self,
        initial,
        expand,
        *,
        chance=False,
        key=None,
        workers=1,
        batch_limit: int | None = None,
    ):
        workers, _ = _backend(workers, None)
        batch_limit = _batch_limit(batch_limit)
        self._table = _recurrent(initial, expand, chance, key, workers, batch_limit)

    def materialize(
        self, max_states: int, *, batch_limit: int = 1024, workers=1, cuda=None
    ) -> "Table":
        """Enumerate a finite callback once and return a CPU or CUDA Table.

        Supply a collision-free key when creating the model, or cache=True for column inputs. Equal live states must have the same predictions and transitions. State indices of the original predictions are preserved. The limit counts all initial positions and every distinct new state, including terminal predictions.

        Each call receives legal edges in discovery order and respects both the method and constructor batch limits. The request row is the parent table index, and visit is zero. A callback failure or an exceeded limit discards the partial table. Subsequent searches on the returned table make no callbacks.
        """
        return Table._wrap(
            self._materialize(max_states, batch_limit, workers, cuda, None)
        )

    def materialize_f32(
        self,
        max_states: int,
        *,
        batch_limit: int = 1024,
        workers=1,
        cuda=None,
        compensated: bool = False,
    ) -> "F32Table":
        """Enumerate as in materialize, writing rewards and discounts directly in float32.

        Live state keys still have to agree on double-precision predictions.
        Rejects overflow and loss of prior support. CUDA uploads only the final
        single-precision table. Pass compensated=True to carry backup residuals.
        """
        if not isinstance(compensated, bool):
            raise TypeError("compensated must be a bool")
        return F32Table._wrap(
            self._materialize(max_states, batch_limit, workers, cuda, compensated)
        )

    def _materialize(self, max_states, batch_limit, workers, cuda, f32_compensated):
        workers, cuda = _backend(workers, cuda)
        limit = _integer("max_states", max_states)
        size = _integer("batch_limit", batch_limit)
        if min(limit, size) < 1:
            raise ValueError("expected positive state and batch limits")
        return self._table.materialize(limit, size, workers, cuda, f32_compensated)

    @classmethod
    def from_columns(
        cls,
        initial,
        expand,
        *,
        chance=False,
        cache=False,
        workers=1,
        structured=False,
        batch_limit: int | None = None,
    ):
        """Call a vectorized NumPy model for each batch of new edges.

        Supply an ArrayPrediction with state [batch, ...], player [batch], value [batch, players], legal and priors [batch, actions], and optional chance [batch]. Keep the numeric state data type and shape after the leading dimension constant. Legal and chance are Boolean. The callback takes an ArrayExpansion and returns an ArrayTransition with a child batch, reward [batch, players], and discount [batch]. Only the requested edges appear, in row order, without padding.

        With structured=True, state can contain nested dictionaries, tuples, named tuples, lists, and None. Leaves are numeric arrays sharing a batch dimension. Preserve every key, container type, leaf data type, and trailing shape. The callback receives read-only views that can have gaps or lack alignment.

        With cache=True, identical state bytes and actions must imply identical predictions. This applies only within one search. Padded extended-precision states require cache=False.

        As with Recurrent, batch_limit caps the rows per callback after cache lookup. The last group of a visit may be smaller.
        """
        model = cls.__new__(cls)
        workers, _ = _backend(workers, None)
        batch_limit = _batch_limit(batch_limit)
        model._table = _columns(
            initial, expand, chance, cache, workers, structured, batch_limit
        )
        return model


class F32Table(_FiniteTable):
    """Pack rows or columns directly in single precision, or use Table.to_f32().

    The direct builders normalize one row at a time in float64. They skip the full float64 table. For model transformations such as frozen network evaluation or reward shaping, apply them to Table before conversion.

    Search uses float32 on the original device, including selection and backup. Floating results widen to float64 without renormalization. CUDA searches accept cuda_batch_limit. Value and policy updates accept float64 inputs and return another F32Table with the same compensation setting. They reject overflows and positive priors that would round to zero. Use targets_for to apply root rules to widened visited scores. Use retain_tree=True to preserve the single-precision search and revalue its visited branches in double precision.
    """

    __slots__ = ()

    def __init__(self, rows, *, workers=1, cuda=None, compensated=False):
        workers, cuda = _backend(workers, cuda)
        self._table = NativeTable.from_f32(
            [_node(row) for row in rows], None, workers, cuda, compensated
        )

    @classmethod
    def from_columns(
        cls,
        *,
        player,
        value,
        legal,
        priors,
        child,
        reward,
        discount,
        chance=None,
        workers=1,
        cuda=None,
        compensated=False,
    ):
        """Use the same shapes and immutable input snapshots as Table.from_columns.

        NumPy float32 columns stay in that format when all real inputs fit.
        Float64 and mixed inputs keep double precision through normalization.
        """
        data = _column_data(
            player, value, legal, priors, child, reward, discount, chance
        )
        packed = _column_buffers(data, single=True) if cls is F32Table else None
        if packed is None:
            return cls(
                _column_rows(data), workers=workers, cuda=cuda, compensated=compensated
            )
        workers, cuda = _backend(workers, cuda)
        return cls._wrap(NativeTable.from_f32(None, packed, workers, cuda, compensated))

    @staticmethod
    def _wrap(native):
        model = F32Table.__new__(F32Table)
        model._table = native
        return model


class Table(_FiniteTable):
    """An immutable model. Supply one mapping per state or call from_columns.

    Each row holds player, value, legal, priors, child, reward, discount, and optionally chance. Actions keep slot order. A missing move has legal=False. Optionally supply features of shape [states, inputs] and frozen weights (inputs, hidden, outputs, data) exported by the Burn MLP. Evaluate legal logits and values once per decision. Chance and terminal rows stay fixed. Set center_chance=True to center chance rewards on the one-step mean after evaluating the network. This preserves expected returns and can change individual outcomes. Set lookahead to a positive temperature to replace decision priors with a softmax over one-step returns after evaluating any supplied network. Supply potential of shape [states, players] to recenter rewards and values after evaluating the network and priors. Use zero at terminals. Pass workers=N to share independent roots across up to N CPU threads or cuda=0 to upload the model once and reuse it on the first GPU.
    """

    __slots__ = ()

    def __init__(
        self,
        rows,
        *,
        workers=1,
        cuda=None,
        features=None,
        weights=None,
        lookahead=None,
        potential=None,
        center_chance=False,
    ):
        workers, cuda = _backend(workers, cuda)
        nodes = [_node(row) for row in rows]
        self._table = NativeTable(
            nodes,
            workers,
            cuda,
            _network(
                len(nodes),
                len(nodes[0][2]) + len(nodes[0][3]) if nodes else 0,
                features,
                weights,
            ),
            lookahead,
            _host(potential),
            center_chance,
        )

    @classmethod
    def from_columns(
        cls,
        *,
        player,
        value,
        legal,
        priors,
        child,
        reward,
        discount,
        chance=None,
        features=None,
        weights=None,
        lookahead=None,
        potential=None,
        center_chance=False,
        workers=1,
        cuda=None,
    ):
        """Convert columns with a common leading state dimension to an owned table.

        Use player and optional chance vectors, value[states, players], reward[states, actions, players] and legal, priors, child and discount matrices of shape [states, actions]. With NumPy, supply integer indices, Boolean masks and real numbers to pack whole arrays. The table is independent of subsequent input changes. Mixed inputs and lists still work without NumPy.
        """
        data = _column_data(
            player, value, legal, priors, child, reward, discount, chance
        )
        packed = _table_columns(data) if cls is Table else None
        if packed is not None:
            workers, cuda = _backend(workers, cuda)
            model = cls.__new__(cls)
            model._table = NativeTable.from_columns(
                packed,
                workers,
                cuda,
                _network(
                    len(player), value.shape[1] + legal.shape[1], features, weights
                ),
                lookahead,
                _host(potential),
                center_chance,
            )
            return model
        return cls(
            _column_rows(data),
            workers=workers,
            cuda=cuda,
            features=features,
            weights=weights,
            lookahead=lookahead,
            potential=potential,
            center_chance=center_chance,
        )

    def to_f32(self, *, compensated: bool = False) -> F32Table:
        """Make a single-precision snapshot with the same CPU worker limit or CUDA device.

        Keeps the original table unchanged. Rejects overflows and positive priors that would round to zero.

        With compensated=True, deterministic multi-step backups combine the latest sample and the previous total in float64. One extra float32 per node and player retains the rounding error. This can preserve ties between equal empirical means. It cannot restore information lost when converting the model or computing a sample.
        """
        return F32Table._wrap(self._table.to_f32(compensated))

    @staticmethod
    def _wrap(native):
        model = Table.__new__(Table)
        model._table = native
        return model
