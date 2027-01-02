"""Shared trajectory shapes, element types and action columns."""

from ._returns import TraceBatch, _pack, _slots


def _check_options(gamma, advantages, arrays):
    if gamma is None:
        raise TypeError("expected a discount")
    if not isinstance(advantages, bool) or not isinstance(arrays, bool):
        raise TypeError("advantages and arrays must be booleans")


def _actions(native, options, rewards, discounts, next_actions, successors, behavior):
    shape, inputs = _action_inputs(
        rewards, discounts, next_actions, successors, behavior
    )
    batch = native.traces(*options, shape[1], inputs)
    return TraceBatch._from_roots(shape, batch)


def _action_inputs(rewards, discounts, next_actions, successors, behavior):
    steps = len(rewards)
    if not steps or not len(rewards[0]):
        raise ValueError("expected a nonempty [steps, lanes] matrix")
    shape = (steps, len(rewards[0]))
    taken = (steps - 1, shape[1])
    if next_actions is None:
        raise TypeError("expected next actions")
    return shape, (
        _pack(rewards, shape),
        _pack(discounts, shape),
        _slots(next_actions, taken, signed=True),
        _slots(successors, shape),
        None if behavior is None else _pack(behavior, taken),
    )


def _states(
    native,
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
):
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
    return shape, native.vtrace(*options, shape[1], inputs, gamma)


def _decisions(
    rewards,
    discounts,
    actions,
    behavior,
    roots,
    cuts,
    bootstrap,
    players=None,
    *,
    bootstrap_roots=None,
    buffer=False,
):
    if not len(rewards) or not len(rewards[0]):
        raise ValueError("expected nonempty steps and lanes")
    if actions is None or behavior is None:
        raise TypeError("expected current actions and behavior probabilities")
    shape = (len(rewards), len(rewards[0]))
    if bootstrap is not None and bootstrap_roots is not None:
        raise ValueError("choose bootstrap or bootstrap_roots")
    # On CUDA, acquiring typed buffers saves time on larger batches.
    buffer = buffer and shape[0] * shape[1] > 256
    payoffs = shape if players is None else (*shape, players)
    return payoffs, (
        _pack(rewards, payoffs, buffer=buffer),
        _pack(discounts, shape, buffer=buffer),
        _slots(actions, shape, buffer=buffer),
        _pack(behavior, shape, buffer=buffer),
        _slots(roots, shape, buffer=buffer),
        _slots(cuts, shape, mask=True, buffer=buffer),
        None if bootstrap is None else _pack(bootstrap, payoffs, buffer=buffer),
        _slots(bootstrap_roots, shape, buffer=buffer),
    )
