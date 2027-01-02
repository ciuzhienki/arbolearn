"""Use the same recorded actions to evaluate several fixed policies."""

from typing import NamedTuple, Protocol

from ._recording import _action_inputs, _actions, _check_options, _decisions
from ._returns import AdvantageBatch, TraceBatch, _matrix
from ._targets import RootBatch, RootTargets, VectorTargets


class _CudaArray(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    def __dlpack_device__(self) -> tuple[int, int]: ...

    def __dlpack__(
        self, stream=None, *, max_version=None, dl_device=None, copy=None
    ): ...


class CudaTargets(NamedTuple):
    """Independent, single-use DLPack exports for a policy and a value array."""

    policy: _CudaArray
    value: _CudaArray


def _cuda_targets(source, *args) -> CudaTargets:
    export = getattr(source, "cuda_targets", None)
    if export is None:
        raise BufferError("expected a CUDA build and CUDA decisions")
    return CudaTargets(*export(*args))


class _DecisionOps:
    """Hold a fixed policy and attach state decisions, with scalar or vector rewards."""

    __slots__ = ("_batch",)

    def __init__(self, native):
        self._batch = native

    def cuda_targets(self) -> CudaTargets:
        """Copy both float64 arrays on their CUDA device for a DLPack consumer.

        Pass each field to from_dlpack once. Before transferring ownership,
        copy=True can request extra same-device copies. The arrays have the same shapes as
        targets(arrays=True). They can outlive this batch and downstream writes
        leave it unchanged. The copies complete before return. CPU decisions and
        requests to move the arrays to a different device raise BufferError.
        """
        return _cuda_targets(self._batch, len(self.shape) == 2)

    def with_critic(self, critic: RootBatch) -> "PreparedRoots":
        """Keep the saved policy, and replace all values by one scalar critic.

        Pass a RootBatch on the same device with the same rows and slots. If it contains two tables, the second supplies Q. Its counts are unused. Its mask must cover every action with positive probability and every recorded action queried later, including unvisited moves. The original snapshot stays valid.
        """
        return PreparedRoots(self._batch.with_critic(self._critic(critic)))

    def critic_values(self, critic: RootBatch, *, arrays: bool = False):
        """Evaluate a fixed policy once, returning one payoff per row.

        The shape and support rules are the same as for with_critic. Only the
        values and validation status need to leave the GPU. Use arrays=True
        for a read-only NumPy array.
        """
        if not isinstance(arrays, bool):
            raise TypeError("arrays must be a boolean")
        data = self._batch.critic_values(self._critic(critic))
        return _matrix(data, self.shape[:1], arrays)

    def _critic(self, critic: RootBatch):
        if not isinstance(critic, RootBatch):
            raise TypeError("expected a RootBatch critic")
        if self.shape[:2] != critic.shape:
            raise ValueError("policy and critic must have the same rows and slots")
        return critic._batch

    def _inputs(
        self,
        rewards,
        discounts,
        actions,
        behavior,
        roots,
        cuts,
        bootstrap,
        bootstrap_roots,
    ):
        return _decisions(
            rewards,
            discounts,
            actions,
            behavior,
            roots,
            cuts,
            bootstrap,
            self.shape[2] if len(self.shape) == 3 else None,
            bootstrap_roots=bootstrap_roots,
            buffer=self._batch.on_device,
        )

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
    ):
        """Back up the recorded decisions once. Inputs have the same meaning as in `vtrace`.

        Set advantages=True for centered corrections. The CPU can combine the lookup and reverse pass for one or two players. Use `vtrace` or `advantages` to prepare reusable inputs for several scans or compensated summation.
        """
        _check_options(gamma, advantages, arrays)
        shape, inputs = self._inputs(
            rewards,
            discounts,
            actions,
            behavior,
            roots,
            cuts,
            bootstrap,
            bootstrap_roots,
        )
        result = self._batch.returns(shape[1], inputs, gamma, trace_decay, advantages)
        return _matrix(result, shape, arrays)

    def record(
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
    ) -> "DecisionSteps":
        """Save the recording for several snapshots. Inputs follow `vtrace`.

        Shape checks happen now. The lookup checks the individual transitions under each policy. On CUDA the recording stays on the same device, independent of the label matrices.
        """
        shape, inputs = self._inputs(
            rewards,
            discounts,
            actions,
            behavior,
            roots,
            cuts,
            bootstrap,
            bootstrap_roots,
        )
        if roots is None and shape[0] * shape[1] != self.shape[0]:
            raise ValueError("expected one decision per step and lane")
        cuda = self._batch.on_device
        data = self._batch.record(shape[1], inputs)
        return DecisionSteps(shape, self.shape, cuda, data)

    def _prepare(
        self,
        rewards,
        discounts,
        actions,
        behavior,
        roots,
        cuts,
        bootstrap,
        bootstrap_roots,
        gamma,
    ):
        shape, inputs = self._inputs(
            rewards,
            discounts,
            actions,
            behavior,
            roots,
            cuts,
            bootstrap,
            bootstrap_roots,
        )
        return shape, self._batch.vtrace(shape[1], inputs, gamma)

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
    ) -> TraceBatch:
        """Collect clipped state targets for every player under one policy.

        DecisionBatch uses rewards and optional bootstrap values with shape [steps, lanes, players], including the last axis for one player. PreparedRoots uses [steps, lanes] and checks the eligibility of recorded actions. Other columns always have shape [steps, lanes]. Supply recorded legal actions and their behavior probabilities. A zero target probability gives the current baseline.

        Use roots to index decisions or omit it for one decision per step and lane in time order. At a cut or final step with positive discount and target probability supply the last value before reset in bootstrap or the row of the final observation in bootstrap_roots. The latter reads a new baseline from each snapshot. A zero discount ends the trajectory.
        """
        return TraceBatch._from_roots(
            *self._prepare(
                rewards,
                discounts,
                actions,
                behavior,
                roots,
                cuts,
                bootstrap,
                bootstrap_roots,
                None,
            )
        )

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
    ) -> AdvantageBatch:
        """Use the same columns as `vtrace` and fix gamma before centering each payoff. Matching probabilities give generalized advantages."""
        if gamma is None:
            raise TypeError("expected a discount")
        return AdvantageBatch._from_roots(
            *self._prepare(
                rewards,
                discounts,
                actions,
                behavior,
                roots,
                cuts,
                bootstrap,
                bootstrap_roots,
                gamma,
            )
        )


class DecisionBatch(_DecisionOps):
    """Fixed actor policies and vector baselines produced by Forest.decisions.

    The batch can outlive its forest. CUDA keeps the two label matrices on the GPU until targets() requests a copy.
    """

    __slots__ = ()

    @property
    def shape(self) -> tuple[int, int, int]:
        """Number of decisions, action slots, and players."""
        return self._batch.shape

    def targets(self, *, arrays: bool = False) -> VectorTargets:
        """Read the saved probabilities and baselines. Use arrays=True for read-only NumPy views."""
        if not isinstance(arrays, bool):
            raise TypeError("arrays must be a boolean")
        rows, slots, players = self.shape
        _, policy, value = self._batch.targets()
        return VectorTargets(
            _matrix(policy, (rows, slots), arrays),
            _matrix(value, (rows, players), arrays),
        )


class PreparedRoots(_DecisionOps):
    """A scalar snapshot from RootBatch.prepare or with_critic. Each trajectory uses [steps, lanes]."""

    __slots__ = ()

    @property
    def shape(self) -> tuple[int, int]:
        """Number of roots and action slots."""
        return self._batch.shape[:2]

    def targets(self, *, arrays: bool = False) -> RootTargets:
        """Read the saved root probabilities and scalar values."""
        if not isinstance(arrays, bool):
            raise TypeError("arrays must be a boolean")
        _, policy, value = self._batch.targets()
        return RootTargets(
            _matrix(policy, self.shape, arrays), _matrix(value, self.shape[:1], arrays)
        )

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
    ):
        """Compute Tree Backup or Retrace once. Use traces for several scans.

        Inputs follow traces. Each reward enters the successor. Use behavior for Retrace.
        """
        _check_options(gamma, False, arrays)
        shape, inputs = _action_inputs(
            rewards, discounts, next_actions, successors, behavior
        )
        data = self._batch.action_returns(shape[1], inputs, gamma, trace_decay)
        return _matrix(data, shape, arrays)

    def traces(
        self, rewards, discounts, next_actions, *, successors=None, behavior=None
    ) -> TraceBatch:
        """As RootBatch.traces with the stored rule and workers."""
        return _actions(
            self._batch, (), rewards, discounts, next_actions, successors, behavior
        )

    def record_actions(
        self, rewards, discounts, next_actions, *, successors=None, behavior=None
    ) -> "ActionSteps":
        """Copy the observed edges once, before choosing the next policy or critic.

        The last reward and discount have no next action. A slot of -1 cuts
        the trace and bootstraps. Omit behavior for Tree Backup, supply it for
        Retrace. Each lookup checks the mask of the new snapshot.
        """
        shape, inputs = _action_inputs(
            rewards, discounts, next_actions, successors, behavior
        )
        data = self._batch.record_actions(shape[1], inputs)
        return ActionSteps(shape, self.shape, self._batch.on_device, data)


class _Recording:
    __slots__ = ("_cuda", "_data", "_expected", "_shape")

    def __init__(self, shape, expected, cuda, data):
        self._shape = shape
        self._expected = expected
        self._cuda = cuda
        self._data = data

    @property
    def shape(self) -> tuple[int, int] | tuple[int, int, int]:
        """Steps, physical lanes and, for vector rewards, player count."""
        return self._shape

    @property
    def device_bytes(self) -> int:
        """Recorded CUDA input payload in bytes, excluding outputs and allocator overhead."""
        return self._data.payload_bytes

    @property
    def decision_shape(self) -> tuple[int, int] | tuple[int, int, int]:
        """Required decision rows, action slots and, for vector rewards, player count."""
        return self._expected

    def _check(self, decisions):
        if not isinstance(decisions, _DecisionOps):
            raise TypeError("expected a DecisionBatch or PreparedRoots")
        if decisions.shape != self._expected:
            raise ValueError(f"expected decisions of shape {self._expected}")
        if decisions._batch.on_device != self._cuda:
            raise ValueError("the recording and decisions must use the same backend")
        return decisions._batch


class ActionSteps(_Recording):
    """Recorded successor slots and rewards, independent of the scalar action scores."""

    __slots__ = ()

    def traces(self, decisions: PreparedRoots) -> TraceBatch:
        """Look up a policy and keep the resulting batch for multiple scans."""
        batch = self._check(decisions)
        return TraceBatch._from_roots(self._shape, self._data.traces(batch))

    def returns(
        self,
        decisions: PreparedRoots,
        *,
        gamma: float = 1.0,
        trace_decay: float = 1.0,
        arrays: bool = False,
    ):
        """Read Tree Backup or Retrace returns under the supplied snapshot."""
        _check_options(gamma, False, arrays)
        batch = self._check(decisions)
        data = self._data.returns(batch, gamma, trace_decay)
        return _matrix(data, self._shape, arrays)


class DecisionSteps(_Recording):
    """Immutable trajectories produced by DecisionBatch.record or PreparedRoots.record.

    Supply another snapshot with the same decision, action, and player order on the same backend. The original model, forest, decisions, and input arrays may all be released.
    """

    __slots__ = ()

    def _prepare(self, decisions, gamma):
        batch = self._check(decisions)
        return self._data.vtrace(batch, gamma)

    def vtrace(self, decisions: DecisionBatch | PreparedRoots) -> TraceBatch:
        """Look up this snapshot and keep a reusable state return batch."""
        return TraceBatch._from_roots(self._shape, self._prepare(decisions, None))

    def advantages(
        self, decisions: DecisionBatch | PreparedRoots, *, gamma: float = 1.0
    ) -> AdvantageBatch:
        """Look up the same observations under a new policy and form centered edges."""
        if gamma is None:
            raise TypeError("expected a discount")
        return AdvantageBatch._from_roots(self._shape, self._prepare(decisions, gamma))

    def returns(
        self,
        decisions: DecisionBatch | PreparedRoots,
        *,
        gamma: float = 1.0,
        trace_decay: float = 1.0,
        advantages: bool = False,
        arrays: bool = False,
    ):
        """Look up the supplied policy once and read the results in payoff order."""
        _check_options(gamma, advantages, arrays)
        batch = self._check(decisions)
        data = self._data.returns(batch, gamma, trace_decay, advantages)
        return _matrix(data, self._shape, arrays)
