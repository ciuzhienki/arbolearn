"""Search calls and batch results shared by every model."""

from numbers import Integral
from typing import TYPE_CHECKING, NamedTuple

from ._decisions import CudaTargets, DecisionBatch, _cuda_targets
from ._returns import _matrix
from ._rules import RootRule, _rule
from ._targets import RootBatch, VectorTargets

if TYPE_CHECKING:
    from numpy import ndarray


class Result(NamedTuple):
    """Root results in input order, with -1 for rows without a decision."""

    action: list[int]
    visits: list[list[int]]
    value: list[list[float]]
    improved: list[list[float]]
    policy_value: list[list[float]]
    qvalues: list[list[list[float]]]


class ArrayResult(NamedTuple):
    """Read-only NumPy views of six native buffers, with the same axes as Result."""

    action: "ndarray"
    visits: "ndarray"
    value: "ndarray"
    improved: "ndarray"
    policy_value: "ndarray"
    qvalues: "ndarray"


def _host(data):
    return data.tolist() if hasattr(data, "tolist") else data


def _integer(name, value):
    if type(value) is int:
        return value
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"expected an integer for {name}")
    return int(value)


def _backend(workers, cuda):
    workers = _integer("workers", workers)
    if workers < 1:
        raise ValueError("workers must be positive")
    if cuda is not None:
        cuda = _integer("cuda", cuda)
        if cuda < 0:
            raise ValueError("expected a nonnegative CUDA index")
    return workers, cuda


def _seed(value):
    value = _integer("seed", value)
    if not 0 <= value < 2**64:
        raise ValueError("expected an unsigned 64-bit seed")
    return value


def _unpack(packed, rows, arrays):
    actions, players, *buffers = packed
    slots = (rows, actions)
    vectors = (rows, players)
    shapes = [(rows,), slots, vectors, slots, vectors, (*slots, players)]
    if arrays:
        import numpy as np

        dtypes = [np.int64, np.uint32, *([np.float64] * 4)]
        return ArrayResult(
            *(
                np.frombuffer(b, kind).reshape(shape)
                for b, kind, shape in zip(buffers, dtypes, shapes, strict=True)
            )
        )
    return Result(
        *(
            memoryview(b).cast(kind, shape).tolist()
            for b, kind, shape in zip(buffers, "qIdddd", shapes, strict=True)
        )
    )


def _options(
    *, use_visits=False, epsilon=None, temperature=None, elite=None, argmax=False
):
    return use_visits, _rule(use_visits, epsilon, temperature, elite, argmax)


class TreeRule(RootRule, total=False):
    """Interior decisions can use the original prediction when actions or outcomes are missing."""

    complete_chance: bool
    keep_prediction: bool
    prior_coverage: bool
    trace_decay: float
    horizon: int
    empirical_horizon: int


def _tree_options(
    *,
    complete_chance=False,
    keep_prediction=False,
    trace_decay=1.0,
    prior_coverage=False,
    horizon=None,
    empirical_horizon=None,
    **options,
):
    flags = (complete_chance, keep_prediction, prior_coverage)
    if not all(isinstance(flag, bool) for flag in flags):
        raise TypeError(
            "complete_chance, keep_prediction and prior_coverage must be booleans"
        )
    empirical = empirical_horizon is not None
    if empirical:
        if horizon is not None:
            raise ValueError("choose horizon or empirical_horizon")
        horizon = empirical_horizon
        if options.get("use_visits", False) is False:
            options["use_visits"] = True
    if horizon is not None:
        key = "empirical_horizon" if empirical else "horizon"
        horizon = _integer(key, horizon)
        if not 1 <= horizon < (1 << 32):
            raise ValueError(f"{key} must fit in a positive u32")
    return (
        *_options(**options),
        complete_chance,
        keep_prediction,
        trace_decay,
        prior_coverage,
        horizon,
        empirical,
    )


class Forest:
    """The original search report and numeric trees, independent of the model.

    Keep a forest with search(..., retain_tree=True). Each revaluation reuses the same visited branches and boundary predictions. It needs no model calls and never changes the original report or an earlier RootBatch.
    """

    __slots__ = ("_forest", "_shape")

    def __init__(self, rows, width, native):
        self._shape = (rows, width)
        self._forest = native

    @property
    def tree_bytes(self) -> int:
        """Bytes in the tree planes, excluding results and metadata."""
        return self._forest.tree_bytes

    @property
    def shape(self) -> tuple[int, int]:
        """Number of roots and slots."""
        return self._shape

    def result(self, *, arrays: bool = False) -> Result | ArrayResult:
        """Read the original report, including completed Q for unvisited slots."""
        return _unpack(self._forest.original(), self.shape[0], arrays)

    def targets(
        self,
        *,
        interior: TreeRule | None = None,
        root: RootRule | None = None,
        arrays: bool = False,
    ) -> VectorTargets:
        """Use one pass to evaluate each actor's policy for every player.

        Supply separate dictionaries for interior decisions and the final root. Each accepts use_visits=True, argmax=True for the first legal maximum, epsilon, temperature, or elite. Both default to greedy with uniform ties. The interior dictionary also accepts complete_chance, keep_prediction, prior_coverage, trace_decay, horizon and empirical_horizon as in revalue. Only visited moves participate at the root. For example, targets(interior={"epsilon": 0.1}, root={"use_visits": True}) preserves the original root visit proportions while changing interior decisions.

        The policy shape is [batch, actions]. Values have shape [batch, players] in the original player order. Set arrays=True for read-only NumPy views.
        """
        if not isinstance(arrays, bool):
            raise TypeError("arrays must be a boolean")
        players, policy, value = self._forest.targets(
            _tree_options(**({} if interior is None else interior)),
            _options(**({} if root is None else root)),
        )
        return VectorTargets(
            _matrix(policy, self.shape, arrays),
            _matrix(value, (self.shape[0], players), arrays),
        )

    def cuda_targets(
        self,
        *,
        interior: TreeRule | None = None,
        root: RootRule | None = None,
    ) -> CudaTargets:
        """Apply targets on CUDA and transfer fresh policy and player values via DLPack."""
        rules = (
            _tree_options(**({} if interior is None else interior)),
            _options(**({} if root is None else root)),
        )
        return _cuda_targets(self._forest, rules)

    def cuda_improved_targets(self) -> CudaTargets:
        """Export the improved policy and its player values, including unvisited mass."""
        return _cuda_targets(self._forest)

    def improved_decisions(self) -> DecisionBatch:
        """Keep the original improved policy and its expected values, including unvisited probabilities.

        Every row needs a decision. A zero budget is allowed. With F32Table, check the mass to 1e-6, normalize in double precision, and recompute values from the original action estimates. result() still returns the raw report. CUDA keeps the matrices on the device. Use with_critic on the result for Tree Backup or Retrace with an independent action scorer.
        """
        return DecisionBatch(self._forest.improved_decisions())

    def decisions(
        self,
        *,
        interior: TreeRule | None = None,
        root: RootRule | None = None,
    ) -> DecisionBatch:
        """Apply the same rules as targets and keep the policy and all baselines for trajectory replay. The decision batch remains usable after dropping the forest."""
        return DecisionBatch(
            self._forest.decisions(
                _tree_options(**({} if interior is None else interior)),
                _options(**({} if root is None else root)),
            )
        )

    def revalue(
        self,
        *,
        player: int = 0,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        complete_chance=False,
        keep_prediction=False,
        prior_coverage=False,
        trace_decay=1.0,
        horizon=None,
        empirical_horizon=None,
    ) -> RootBatch:
        """Apply an interior rule and return the chosen player's visited root scores.

        The default uses greedy decisions for each acting player. Chance probabilities are conditional on covered outcomes by default. At incomplete chance nodes, complete_chance=True adds changes on visited branches to the original afterstate estimate. At incomplete interior decisions, keep_prediction=True lets the actor retain a higher initial prediction. Both options require trustworthy predictions. trace_decay in [0, 1] weights the backed-up value at each interior decision. Weight zero keeps the prediction and one uses the entire backup. Set prior_coverage=True to multiply this weight by the fraction of original prior mass on visited actions. A higher prediction retained by keep_prediction still takes precedence. Chance outcomes do not consume another factor. Every root needs a visited decision. Select a separate root rule on the returned batch. CUDA keeps both snapshots on the device until a result is requested.

        With horizon, stop at the original prediction after this many
        transitions and apply the chosen policy above it. With
        empirical_horizon, keep the original visit backup with one
        vote for each prediction and stop at the given transition depth.
        The first action has depth one. This implies use_visits and requires
        the default completion and trace settings.
        """
        player = _integer("player", player)
        if player < 0:
            raise ValueError("expected a nonnegative player index")
        options = _tree_options(
            use_visits=use_visits,
            epsilon=epsilon,
            temperature=temperature,
            elite=elite,
            argmax=argmax,
            complete_chance=complete_chance,
            keep_prediction=keep_prediction,
            prior_coverage=prior_coverage,
            trace_decay=trace_decay,
            horizon=horizon,
            empirical_horizon=empirical_horizon,
        )
        batch = self._forest.revalue(player, options)
        return RootBatch._from_search(*self.shape, batch)


class _Search:
    __slots__ = ("_table",)

    def search(
        self,
        states,
        *,
        budget: int,
        row_budgets=None,
        row_seeds=None,
        exclude=None,
        rule: str = "tracking",
        candidates: int | None = 16,
        reconsider: bool = False,
        c: float | None = None,
        fpu: float = 0.2,
        transform: str = "standardized",
        root_scale_limit: int | None = None,
        gumbel_scale: float = 0.0,
        max_depth: int | None = None,
        seed: int = 0,
        search_single_action: bool = False,
        trace_decay: float = 1.0,
        arrays: bool = False,
        targets_for: int | None = None,
        retain_tree: bool = False,
        actions_only: bool = False,
        cuda_batch_limit: int | None = None,
    ) -> "Result | ArrayResult | RootBatch | Forest | list[int] | ndarray":
        """Search a sequence of state indices, starting fresh trees every time.

        With arrays=True, return read-only NumPy arrays. Actions are int64, visits are uint32 and all remaining fields are float64. The default list result works without NumPy.

        Use actions_only=True to return only the action list or read-only array, with -1 for rows without a decision. All numerical checks still apply. This returns one word per row from CUDA.

        Set cuda_batch_limit to the maximum number of trees per CUDA workspace. The model stays on the device. Results and noise follow the original row order, even with a shared seed. Use this with host results or targets_for. A root snapshot still stores scores and counts for the full batch.

        Set targets_for to a player index to keep only visited scores and counts in a RootBatch. Every decision needs a visit, including forced moves. On CUDA the snapshot stays on the device. Pass arrays to the snapshot's targets or values method.

        Set retain_tree=True to keep numeric trees for repeated interior decisions. Read the original result with Forest.result() or get new root scores with Forest.revalue(). This retains tree storage for every row until the forest is released.

        Use trace_decay in [0, 1] for lambda returns on the simulated paths. The default keeps the full return. Chance afterstates do not consume an extra factor.

        Set search_single_action to spend visits on forced moves and improve their value targets. By default these rows keep the root estimate.

        Set root_scale_limit=k to use sqrt(min(k, max_visits)) in the final standardized recommendation and policy targets. This leaves allocation, visits and Q unchanged. It has no effect with the Gumbel transform.

        Set reconsider=True to leave tied candidates eligible until the first round at the new width has finished. This requires halving.

        Budgets per row are clipped to [0, budget]. Set candidates to zero for the interior rule or None for adaptive halving. True entries in the optional [batch, actions] exclusion mask apply only at the root. Supply row_seeds to keep the same random draws when splitting or shuffling a batch.
        """
        budget = _integer("budget", budget)
        if not 0 <= budget < 2**31 - 1:
            raise ValueError("budget must be in [0, 2147483646]")
        if root_scale_limit is not None:
            root_scale_limit = _integer("root_scale_limit", root_scale_limit)
            if not 0 < root_scale_limit < 2**32:
                raise ValueError("expected a positive uint32 root scale limit")
        if max_depth is not None:
            max_depth = _integer("max_depth", max_depth)
            if max_depth <= 0:
                raise ValueError("expected a positive depth limit")
            if max_depth >= budget:
                max_depth = None
        if candidates is not None:
            candidates = _integer("candidates", candidates)
            if candidates < 0:
                raise ValueError("expected a nonnegative candidate count")
        if not isinstance(reconsider, bool) or (reconsider and candidates == 0):
            raise ValueError("reconsider must be a boolean and requires halving")
        if c is None:
            c = 2.0 if rule == "uct" else 1.25
        if row_budgets is not None:
            row_budgets = [
                min(budget, max(0, _integer("row budget", n)))
                for n in _host(row_budgets)
            ]
        if row_seeds is not None:
            row_seeds = [_seed(n) for n in _host(row_seeds)]
        options = (
            budget,
            max_depth,
            candidates,
            rule,
            c,
            fpu,
            (transform, root_scale_limit),
            gumbel_scale,
            _seed(seed),
            search_single_action,
            trace_decay,
            reconsider,
        )
        roots = [_integer("state", state) for state in _host(states)]
        if any(state < 0 for state in roots):
            raise ValueError("expected nonnegative state indices")
        request = (roots, options, row_budgets, _host(exclude), row_seeds)
        if not isinstance(retain_tree, bool):
            raise TypeError("retain_tree must be a boolean")
        if not isinstance(actions_only, bool):
            raise TypeError("actions_only must be a boolean")
        limit = None
        if cuda_batch_limit is not None:
            limit = _integer("cuda_batch_limit", cuda_batch_limit)
            if limit < 1:
                raise ValueError("cuda_batch_limit must be positive")
            if retain_tree:
                raise ValueError("cuda_batch_limit cannot retain complete trees")
            if not getattr(self._table, "is_cuda", False):
                raise ValueError("cuda_batch_limit requires a CUDA model")
            limit = min(limit, len(roots) or 1)
        workspace = () if limit is None else (limit,)
        if actions_only:
            if retain_tree or targets_for is not None:
                raise ValueError("actions_only cannot retain a tree or root scores")
            data = self._table.search_actions(request, *workspace)
            if arrays:
                import numpy as np

                return np.frombuffer(data, np.int64)
            return memoryview(data).cast("q").tolist()
        if retain_tree:
            if arrays or targets_for is not None:
                raise ValueError("read arrays or root scores from the retained forest")
            return Forest(len(roots), *self._table.search_forest(request))
        if targets_for is not None:
            player = _integer("targets_for", targets_for)
            if player < 0:
                raise ValueError("expected a nonnegative player index")
            if arrays:
                raise ValueError("use arrays=True when reading the RootBatch")
            width, native = self._table.search_roots(request, player, *workspace)
            return RootBatch._from_search(len(roots), width, native)
        if not arrays:
            return Result(*self._table.search(request, *workspace))

        return _unpack(self._table.search_packed(request, *workspace), len(roots), True)
