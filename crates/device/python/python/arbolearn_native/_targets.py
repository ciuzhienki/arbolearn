"""Scalar root policies and expected values on Rust CPU and CUDA backends."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, NamedTuple

from . import _native
from ._recording import _action_inputs, _actions, _check_options, _decisions, _states
from ._returns import AdvantageBatch, TraceBatch, _device_index, _matrix, _pack, _slots
from ._rules import RootRule, _options

if TYPE_CHECKING:
    from numpy import ndarray

    from ._decisions import CudaTargets, PreparedRoots


class VectorTargets(NamedTuple):
    """A policy per root and its expected payoff for each player in model order."""

    policy: "list[list[float]] | ndarray"
    value: "list[list[float]] | ndarray"


class RootTargets(NamedTuple):
    """Normalized probabilities in slot order and one expected Q per row."""

    policy: "list[list[float]] | ndarray"
    value: "list[float] | ndarray"


def _inputs(qvalues, counts, critic, eligible, cuda):
    cuda = _device_index(cuda)
    try:
        rows = len(qvalues)
        width = len(qvalues[0]) if rows else 0
    except TypeError as exc:
        raise ValueError("expected a [batch, slots] table") from exc
    if not width:
        raise ValueError("expected a nonempty [batch, slots] table")
    shape = (rows, width)
    return shape, (
        width,
        _pack(qvalues, shape, buffer=True),
        _slots(counts, shape, buffer=True),
        _slots(eligible, shape, mask=True, buffer=True),
        cuda,
        None if critic is None else _pack(critic, shape, buffer=True),
    )


def _single_read(table, rule, workers, arrays, *, full):
    shape, inputs = table
    _, options, workers = _options(shape[1], *rule, workers)
    policy, values = _native.NativeRootBatch.once(inputs, options, workers, full)
    result = _matrix(values, (shape[0],), arrays)
    return RootTargets(_matrix(policy, shape, arrays), result) if full else result


class RootBatch:
    """Copy a scalar Q table once to compare several rules on the same inputs.

    Use critic for a separate table of action values. The original scores choose the policy. Values and recorded action corrections use the critic. Both tables, eligibility flags and optional visit counts share the same shape and slot order.

    Mutating the source arrays leaves this batch unchanged.

    Supply a CUDA device index to keep the inputs in GPU memory. Results return to the host.
    """

    __slots__ = ("_batch", "_counted", "_shape")

    def __init__(
        self,
        qvalues,
        *,
        critic=None,
        eligible=None,
        counts=None,
        cuda: int | None = None,
    ):
        self._shape, inputs = _inputs(qvalues, counts, critic, eligible, cuda)
        self._counted = counts is not None
        self._batch = _native.NativeRootBatch(*inputs)

    @classmethod
    def _from_search(cls, rows, width, native):
        snapshot = cls.__new__(cls)
        snapshot._shape = (rows, width)
        snapshot._counted = True
        snapshot._batch = native
        return snapshot

    @property
    def shape(self):
        return self._shape

    def targets(
        self,
        *,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        arrays=False,
        workers=1,
    ) -> RootTargets:
        """Use the rules of root_targets. Set use_visits=True for stored counts.

        The default selects the highest Q, splitting ties uniformly. Use argmax=True to keep the first eligible maximum.
        """
        policy, value = self._run(
            True, use_visits, epsilon, temperature, elite, argmax, workers
        )
        return RootTargets(
            _matrix(policy, self.shape, arrays),
            _matrix(value, (self.shape[0],), arrays),
        )

    def cuda_targets(
        self,
        *,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
    ) -> "CudaTargets":
        """Evaluate one rule on CUDA and transfer its fresh outputs to a learner.

        Uses the same rules and shapes as targets. Pass each field once to
        from_dlpack. The original scores remain available for other rules.
        """
        from ._decisions import _cuda_targets

        counted, options, _ = self._options(
            use_visits, epsilon, temperature, elite, argmax, 1
        )
        return _cuda_targets(self._batch, counted, options)

    def values(
        self,
        *,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        arrays=False,
        workers=1,
    ) -> "list[float] | ndarray":
        """Compute only expected Q, skipping the full probability matrix."""
        _, value = self._run(
            False, use_visits, epsilon, temperature, elite, argmax, workers
        )
        return _matrix(value, (self.shape[0],), arrays)

    def prepare(
        self,
        *,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        workers=1,
    ) -> "PreparedRoots":
        """Fix a rule and worker count for any number of different recordings.

        Shares the critic or original scores and stores one probability per slot plus one value per root.
        One call to `traces`, `vtrace`, or `advantages` can use less space.
        """
        from ._decisions import PreparedRoots

        options = self._options(
            use_visits, epsilon, temperature, elite, argmax, workers
        )
        return PreparedRoots(self._batch.prepare(*options))

    def prepare_many(
        self, rules: Iterable[RootRule], *, workers=1
    ) -> list["PreparedRoots"]:
        """Freeze policies in order, with one CUDA synchronization for the group.

        Pass a nonempty iterable of option dictionaries, for example
        `[{}, {"use_visits": True}, {"temperature": 0.5}]`. Each row of
        scores is shared across the returned policies.
        """
        from ._decisions import PreparedRoots

        requests = [self._options(**opts, workers=workers) for opts in rules]
        return [PreparedRoots(out) for out in self._batch.prepare_many(requests)]

    def traces(
        self,
        rewards,
        discounts,
        next_actions,
        *,
        successors=None,
        behavior=None,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        workers=1,
    ) -> TraceBatch:
        """Attach Tree Backup or Retrace to these scores without exporting a Q or policy matrix.

        Each reward enters a successor observation. Supply rewards and discounts before gamma in shape [steps, lanes]. By default supply one root per successor in time order. Alternatively, use successors of the same shape to index the stored roots, allowing rows to repeat.

        next_actions and optional behavior probabilities have shape [steps - 1, lanes]. They describe the action taken at the successor. Use -1 for a truncation, keeping its bootstrap value. A terminal has discount zero and ignores both indices. Every live recorded slot must be eligible.
        """
        options = self._options(
            use_visits, epsilon, temperature, elite, argmax, workers
        )
        return _actions(
            self._batch, options, rewards, discounts, next_actions, successors, behavior
        )

    def vtrace(
        self,
        rewards,
        discounts,
        actions,
        behavior,
        *,
        roots=None,
        cuts=None,
        bootstrap=None,
        bootstrap_roots=None,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        workers=1,
    ) -> TraceBatch:
        """Gather current values and probabilities from this snapshot for clipped V-trace.

        Use [steps, lanes] for every array, including current action slots and their behavior probabilities. Supply roots for a table with arbitrary indices or leave it out for one root per decision in time-major order. Each slot must be eligible, even when its reward ends the episode.

        A zero discount closes a step. Mark truncations in cuts. For a live truncation or live last step, supply its final value in bootstrap or the row of its final observation in bootstrap_roots. All other entries are ignored.
        """
        options = self._options(
            use_visits, epsilon, temperature, elite, argmax, workers
        )
        shape, batch = _states(
            self._batch,
            rewards,
            discounts,
            actions,
            behavior,
            roots,
            cuts,
            bootstrap,
            bootstrap_roots,
            options,
            None,
        )
        return TraceBatch._from_roots(shape, batch)

    def advantages(
        self,
        rewards,
        discounts,
        actions,
        behavior,
        *,
        gamma: float = 1.0,
        roots=None,
        cuts=None,
        bootstrap=None,
        bootstrap_roots=None,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        workers=1,
    ) -> AdvantageBatch:
        """Gather centered V-trace corrections directly from search.

        Use the same inputs and current slots as `vtrace`. Gamma is fixed when preparing the batch. With matching behavior and target probabilities the result is GAE. A zero effective discount ignores bootstrap. A cut keeps its final value and ends the path.
        """
        if gamma is None:
            raise TypeError("expected a discount")
        options = self._options(
            use_visits, epsilon, temperature, elite, argmax, workers
        )
        shape, batch = _states(
            self._batch,
            rewards,
            discounts,
            actions,
            behavior,
            roots,
            cuts,
            bootstrap,
            bootstrap_roots,
            options,
            gamma,
        )
        return AdvantageBatch._from_roots(shape, batch)

    def returns(
        self,
        rewards,
        discounts,
        actions,
        behavior,
        *,
        roots=None,
        cuts=None,
        bootstrap=None,
        bootstrap_roots=None,
        gamma: float = 1.0,
        trace_decay: float = 1.0,
        advantages: bool = False,
        arrays: bool = False,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        workers=1,
    ):
        """Apply the current rule and scan V-trace once, optionally in advantage coordinates.

        The columns follow vtrace. For more than one scan with the same
        evidence, use vtrace or advantages to keep the prepared edges.
        """
        _check_options(gamma, advantages, arrays)
        options = self._options(
            use_visits, epsilon, temperature, elite, argmax, workers
        )
        shape, inputs = _decisions(
            rewards,
            discounts,
            actions,
            behavior,
            roots,
            cuts,
            bootstrap,
            bootstrap_roots=bootstrap_roots,
        )
        out = self._batch.scan(
            options, shape[1], inputs, (gamma, trace_decay, advantages)
        )
        return _matrix(out, shape, arrays)

    def action_returns(
        self,
        rewards,
        discounts,
        next_actions,
        *,
        successors=None,
        behavior=None,
        gamma: float = 1.0,
        trace_decay: float = 1.0,
        arrays: bool = False,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        workers=1,
    ):
        """Use the current rule for Tree Backup or Retrace once. Inputs follow traces."""
        _check_options(gamma, False, arrays)
        options = self._options(
            use_visits, epsilon, temperature, elite, argmax, workers
        )
        shape, inputs = _action_inputs(
            rewards, discounts, next_actions, successors, behavior
        )
        out = self._batch.scan(options, shape[1], inputs, (gamma, trace_decay, None))
        return _matrix(out, shape, arrays)

    def _run(self, full, use_visits, epsilon, temperature, elite, argmax, workers):
        options = self._options(
            use_visits, epsilon, temperature, elite, argmax, workers
        )
        return self._batch.run(*options, full)

    def _options(
        self,
        use_visits=False,
        epsilon=None,
        temperature=None,
        elite=None,
        argmax=False,
        workers=1,
    ):
        args = _options(
            self.shape[1], use_visits, epsilon, temperature, elite, argmax, workers
        )
        if use_visits and not self._counted:
            raise ValueError("supply counts to RootBatch before using visits")
        return args


def root_targets(
    qvalues,
    *,
    visits=None,
    critic=None,
    epsilon=None,
    temperature=None,
    elite=None,
    argmax=False,
    eligible=None,
    arrays=False,
    workers=1,
    cuda: int | None = None,
) -> RootTargets:
    """Compute scalar policy and value targets from a nonempty [batch, slots] table.

    With no options, split mass equally over the tied maxima. Use argmax=True to give the first legal maximum probability one.

    Choose one of argmax (first maximum), visits (counts), epsilon (uniform exploration), temperature (Boltzmann), and elite (top k with shared boundary ties). Slots are separate draws.

    Pass critic to evaluate this policy on separate action values. For a Double Q target use argmax=True with online scores and a frozen critic.

    A boolean eligible mask of the same shape excludes slots before weighting. For example, pass eligible=result.visits > 0 for a visited-only target.

    Use workers to limit the number of CPU threads. The default is one. Inputs may be Python sequences. With arrays=True both outputs are read-only float64 NumPy views.

    On CUDA, supply a device index and keep workers=1. Use RootBatch for repeated calls.
    """
    return _single_read(
        _inputs(qvalues, visits, critic, eligible, cuda),
        (visits is not None, epsilon, temperature, elite, argmax),
        workers,
        arrays,
        full=True,
    )


def root_values(
    qvalues,
    *,
    visits=None,
    critic=None,
    epsilon=None,
    temperature=None,
    elite=None,
    argmax=False,
    eligible=None,
    arrays=False,
    workers=1,
    cuda: int | None = None,
) -> "list[float] | ndarray":
    """Read the value of each root without returning a policy matrix.

    The rules and validation match root_targets. When visits and a separate
    critic are supplied, only counts and critic values are needed on CUDA.
    Use RootBatch.values to keep the inputs for another policy.
    """
    return _single_read(
        _inputs(qvalues, visits, critic, eligible, cuda),
        (visits is not None, epsilon, temperature, elite, argmax),
        workers,
        arrays,
        full=False,
    )
