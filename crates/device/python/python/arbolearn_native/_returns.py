"""Off-policy returns using the Rust time-major scan."""

from array import array
from numbers import Integral

from ._native import NativeTraces


def _pack(data, shape, *, buffer=False):
    if hasattr(data, "__array__"):
        import numpy as np

        a = np.asarray(data, dtype=np.float64, order="C")
        if a.shape != shape:
            raise ValueError(f"expected a matrix of shape {shape}")
        if buffer:
            if not a.size:
                return _empty_column()
            return a if a.flags.aligned else a.copy()
        return a.tobytes()

    steps, lanes, *tail = shape
    if len(data) != steps:
        raise ValueError(f"expected {steps} time steps")
    packed = array("d")
    for row in data:
        if len(row) != lanes:
            raise ValueError(f"expected {lanes} entries per step")
        if tail:
            for payoff in row:
                if not hasattr(payoff, "__len__") or len(payoff) != tail[0]:
                    raise ValueError(f"expected {tail[0]} coordinates per payoff")
                packed.extend(payoff)
        else:
            packed.extend(row)
    if buffer:
        return packed if packed else _empty_column()
    return packed.tobytes()


def _empty_column():
    # A one-step trajectory has no following actions. Some Python builds
    # export unaligned addresses for empty arrays. Slice a real f64 instead.
    return memoryview(array("d", [0.0]))[:0]


def _slots(data, shape, mask=False, *, signed=False, buffer=False):
    if data is None:
        return None
    low, high = (-(2**31), 2**31 - 1) if signed else (0, 2**32 - 1)
    if hasattr(data, "__array__"):
        import numpy as np

        a = np.asarray(data)
        if a.shape != shape:
            raise ValueError(f"expected a matrix of shape {shape}")
        if mask:
            if a.dtype.kind != "b":
                raise TypeError("expected a boolean mask")
            flags = np.asarray(a, dtype=np.bool_, order="C").view(np.uint8)
            return flags if buffer else flags.tobytes()
        if a.dtype.kind not in "iu":
            raise TypeError("expected integer indices or visit counts")
        limits = np.iinfo(a.dtype)
        if a.size and (
            (limits.min < low and int(a.min()) < low)
            or (limits.max > high and int(a.max()) > high)
        ):
            raise ValueError(f"expected integers in [{low}, {high}]")
        dtype = np.int32 if signed else np.uint32
        a = np.asarray(a, dtype=dtype, order="C")
        if buffer:
            return a if a.flags.aligned else a.copy()
        return a.tobytes()

    rows, width = shape
    if len(data) != rows:
        raise ValueError(f"expected {rows} rows")
    packed = array("B" if mask else ("i" if signed else "I"))
    if not mask and packed.itemsize != 4:
        raise RuntimeError("expected a 32-bit integer")
    for row in data:
        if len(row) != width:
            raise ValueError(f"expected {width} columns")
        for x in row:
            if mask:
                if not isinstance(x, bool):
                    raise TypeError("expected a boolean mask")
            else:
                if not isinstance(x, Integral) or isinstance(x, bool):
                    raise TypeError("expected integer indices or visit counts")
                if not low <= int(x) <= high:
                    raise ValueError(f"expected integers in [{low}, {high}]")
            packed.append(x)
    return packed if buffer else packed.tobytes()


def _shape(rewards):
    if not len(rewards) or not len(rewards[0]):
        raise ValueError("expected a nonempty [steps, lanes] matrix")
    return len(rewards), len(rewards[0])


def _columns(rewards, discounts, values, qvalues, target, behavior):
    shape = _shape(rewards)
    steps, lanes = shape
    columns = [_pack(x, shape, buffer=True) for x in (rewards, discounts, values)]
    actions = (qvalues, target)
    if behavior is not None:
        actions += (behavior,)
    columns.extend(_pack(x, (steps - 1, lanes), buffer=True) for x in actions)
    return shape, columns


def _matrix(data, shape, arrays):
    if arrays:
        import numpy as np

        return np.frombuffer(data, np.float64).reshape(shape)
    return memoryview(data).cast("d", shape=shape).tolist()


def _device_index(cuda):
    if cuda is not None:
        if isinstance(cuda, bool) or not isinstance(cuda, Integral):
            raise TypeError("expected an integer CUDA index")
        if cuda < 0:
            raise ValueError("expected a nonnegative CUDA index")
        cuda = int(cuda)
    return cuda


def _state_values(rewards, discounts, values, next_values, target, behavior, cuts):
    shape = _shape(rewards)
    if (target is None) != (behavior is None):
        raise ValueError("supply target and behavior together")
    columns = [_pack(x, shape, buffer=True) for x in (rewards, discounts)]
    if next_values is None:
        steps, lanes = shape
        columns.append(_pack(values, (steps + 1, lanes), buffer=True))
    else:
        columns.extend(_pack(x, shape, buffer=True) for x in (values, next_values))
    if target is not None:
        columns.extend(_pack(x, shape, buffer=True) for x in (target, behavior))
    flags = _slots(cuts, shape, mask=True, buffer=True)
    return shape, columns, flags


class _FrozenTraces:
    __slots__ = ("_batch", "_shape")

    @classmethod
    def _from_roots(cls, shape, native):
        traces = cls.__new__(cls)
        traces._shape = shape
        traces._batch = native
        return traces

    def _run(self, gamma, decay, arrays, compensated):
        if not isinstance(compensated, bool):
            raise TypeError("expected a Boolean for compensated")
        data = self._batch.run(gamma, decay, compensated)
        return _matrix(data, self._shape, arrays)

    @property
    def input_bytes(self) -> int:
        """Bytes in the frozen input columns, excluding outputs and workspaces."""
        return self._batch.input_bytes

    @property
    def shape(self):
        """Time steps, independent lanes, and for a DecisionBatch the player count."""
        return self._shape


class TraceBatch(_FrozenTraces):
    """Prepare scalar off-policy targets without importing JAX.

    Rewards, task discounts before gamma, and next state values have shape [steps, lanes].

    Q and target probabilities for the next action have shape [steps - 1, lanes].

    Supply behavior probabilities for Retrace. Omit them for Tree Backup.

    At a terminal use discount zero. At an internal truncation supply the final value.

    Cut that trace with target probability zero and behavior probability one.

    The last row in each lane already ends a window.

    Keep arrays unchanged until construction returns. The snapshot then owns
    the predictions. Large CUDA uploads can reuse the shared root staging pool.
    """

    __slots__ = ()

    def __init__(
        self,
        rewards,
        discounts,
        values,
        qvalues,
        target,
        *,
        behavior=None,
        cuda: int | None = None,
    ):
        cuda = _device_index(cuda)
        self._shape, columns = _columns(
            rewards, discounts, values, qvalues, target, behavior
        )
        _, lanes = self._shape
        self._batch = NativeTraces(lanes, columns, cuda)

    @classmethod
    def from_edges(cls, rewards, discounts, *, cuda: int | None = None):
        """Freeze ordinary search paths in [steps, lanes] order.

        Each edge maps a continuation to reward + discount * continuation. The last continuation is zero. To bootstrap a lane, add a final payoff or fold it into the last reward. Run with both factors one for the original path, or multiply the discounts by gamma and trace_decay.
        """
        shape = _shape(rewards)
        native = NativeTraces.edges(
            shape[1],
            _pack(rewards, shape, buffer=True),
            _pack(discounts, shape, buffer=True),
            _device_index(cuda),
        )
        return cls._from_roots(shape, native)

    @classmethod
    def vtrace(
        cls,
        rewards,
        discounts,
        values,
        next_values=None,
        *,
        target=None,
        behavior=None,
        cuts=None,
        cuda: int | None = None,
    ):
        """Prepare state-value targets with both importance thresholds at one.

        Use the same [steps, lanes] shape for all arguments. Values and optional probabilities belong to the current decision, even at the last step. Supply both target and behavior for the recorded action or neither for on-policy lambda returns. Mark a time limit with cuts set to True. Use the final observation for next_values. Zero discount ignores next_values.

        Omit next_values to supply values with one extra bootstrap row. A live
        successor then uses the next row of the same lane, even at a cut. Use
        explicit next_values for time limits followed by resets.

        Run the returned batch with gamma and trace_decay. For small differences against a large baseline use AdvantageBatch.
        """
        cuda = _device_index(cuda)
        shape, columns, flags = _state_values(
            rewards, discounts, values, next_values, target, behavior, cuts
        )
        native = NativeTraces.vtrace(shape[1], columns, flags, cuda, None)
        return cls._from_roots(shape, native)

    def run(
        self,
        *,
        gamma: float = 1.0,
        trace_decay: float = 1.0,
        arrays: bool = False,
        compensated: bool = False,
    ):
        """Return a fresh list or a read-only NumPy view in the original reward shape.

        Set compensated=True to carry a rounding correction between steps. This costs extra work and cannot recover rounding in the frozen inputs.
        """
        return self._run(gamma, trace_decay, arrays, compensated)


class AdvantageBatch(_FrozenTraces):
    """Freeze centered backups at one gamma for CPU or CUDA.

    Shapes and boundary conventions match TraceBatch.vtrace. Omit the action probabilities for GAE. Both probabilities give clipped V-trace advantages. Change trace_decay on each scan.
    """

    def __init__(
        self,
        rewards,
        discounts,
        values,
        next_values=None,
        *,
        target=None,
        behavior=None,
        cuts=None,
        gamma: float = 1.0,
        cuda: int | None = None,
    ):
        if gamma is None:
            raise TypeError("expected a discount")
        self._shape, columns, flags = _state_values(
            rewards, discounts, values, next_values, target, behavior, cuts
        )
        self._batch = NativeTraces.vtrace(
            self._shape[1], columns, flags, _device_index(cuda), gamma
        )

    def run(
        self,
        *,
        trace_decay: float = 1.0,
        arrays: bool = False,
        compensated: bool = False,
    ):
        """Return the advantages as a list or a read-only NumPy view.

        Set compensated=True to carry a rounding correction between steps. Each local prediction error has already been rounded.
        """
        return self._run(1.0, trace_decay, arrays, compensated)


def off_policy_returns(
    rewards,
    discounts,
    values,
    qvalues,
    target,
    *,
    behavior=None,
    gamma: float = 1.0,
    trace_decay: float = 1.0,
    arrays: bool = False,
    cuda: int | None = None,
):
    """Evaluate a batch once. Shapes and boundary conventions match TraceBatch.

    The CPU path reads the input columns directly. Reuse a TraceBatch for multiple calls on the same data.
    """
    if cuda is not None:
        batch = TraceBatch(
            rewards, discounts, values, qvalues, target, behavior=behavior, cuda=cuda
        )
        return batch.run(gamma=gamma, trace_decay=trace_decay, arrays=arrays)
    shape, columns = _columns(rewards, discounts, values, qvalues, target, behavior)
    data = NativeTraces.scan(shape[1], columns, gamma, trace_decay)
    return _matrix(data, shape, arrays)


def vtrace(
    rewards,
    discounts,
    values,
    next_values=None,
    *,
    target=None,
    behavior=None,
    cuts=None,
    gamma: float = 1.0,
    trace_decay: float = 1.0,
    advantages: bool = False,
    arrays: bool = False,
    cuda: int | None = None,
    workers: int = 1,
):
    """Compute state targets once with the conventions of TraceBatch.vtrace.

    Omit next_values for a path with one extra row of values. A zero discount
    can separate episodes. Use explicit next_values at live resets.

    With multiple CPU workers, large batches are copied before distributing
    lanes. The default reads borrowed arrays on the calling thread.

    Set advantages=True to compute the centered corrections directly. With no probabilities this gives generalized advantage estimates.

    On CPU, the reverse scan reads the original columns without building a separate batch of edges. Prepare a TraceBatch for repeated evaluations.
    """
    if not isinstance(workers, Integral) or isinstance(workers, bool) or workers < 1:
        raise ValueError("expected a positive worker count")
    if cuda is not None and workers != 1:
        raise ValueError("CUDA requires one worker")
    if gamma is None:
        raise TypeError("expected a discount")
    if not isinstance(advantages, bool):
        raise TypeError("expected a Boolean for advantages")
    shape, columns, flags = _state_values(
        rewards, discounts, values, next_values, target, behavior, cuts
    )
    if cuda is not None:
        batch = NativeTraces.vtrace(
            shape[1], columns, flags, _device_index(cuda), gamma if advantages else None
        )
        result = batch.run(1.0 if advantages else gamma, trace_decay)
    else:
        result = NativeTraces.scan_states(
            shape[1], columns, flags, gamma, trace_decay, advantages, int(workers)
        )
    return _matrix(result, shape, arrays)


def gae(
    rewards,
    discounts,
    values,
    next_values=None,
    *,
    cuts=None,
    gamma: float = 1.0,
    trace_decay: float = 1.0,
    arrays: bool = False,
    cuda: int | None = None,
    workers: int = 1,
):
    """Compute on-policy generalized advantages for [steps, lanes] matrices.

    For a [steps + 1, lanes] path of values, omit next_values.
    Supply the prediction before a reset in next_values. Set cuts at time limits and discount zero at true terminals. The final row always cuts the trace.
    """
    return vtrace(
        rewards,
        discounts,
        values,
        next_values,
        cuts=cuts,
        gamma=gamma,
        trace_decay=trace_decay,
        arrays=arrays,
        cuda=cuda,
        advantages=True,
        workers=workers,
    )
