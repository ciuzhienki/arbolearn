"""Resident Othello fits for comparison with Burn's recorded student.

Use a validated training record and the initial weights from its `weights`
field. Prepare the batches and construct Student before timing. The first
fit includes JIT compilation. Export the last weights and audit the first
update separately.
"""

from functools import cache

import numpy as np

from . import SLOTS, objective


def _settings(record):
    source = record.get("source")
    if source not in ("roots", "children", "tree", "separate"):
        raise ValueError("invalid student value source")
    # Burn's recorded student has constant Adam controls and no decay.
    expected = {
        "rate": 0.001,
        "epsilon": 1e-5,
        "beta1": 0.9,
        "beta2": 0.999,
        "weight_decay": 0.0,
        "policy_decay": 0.0,
    }
    for key, required in expected.items():
        value = record.get(key, None if key in ("rate", "epsilon") else required)
        if type(value) not in (float, int) or value != required:
            raise ValueError(f"unsupported student Adam {key}")
    if record.get("amsgrad", False) is not False:
        raise ValueError("unsupported student Adam variant")
    return source, record["rate"]


def _teacher(policy, legal):
    import burn_net

    rows = burn_net._numeric(policy, "teacher policy", legal.shape)
    if (rows < 0).any() or (rows > 1).any() or rows[~np.asarray(legal)].any():
        raise ValueError("teacher policy assigns invalid or illegal probability")
    target = rows.astype(np.float32)
    if not np.allclose(target.sum(-1, dtype=np.float64), 1, atol=1e-6, rtol=0):
        raise ValueError("teacher policy must sum to one")
    return target


def prepare(net, data, teacher_policy=None):
    """Return resident batches, held-out examples and prebatch time in ms.

    An optional teacher supplies one dense 65-slot distribution per training
    position in its original orientation. Keep the recorded solver values.
    """
    import replay_jax
    from training_record import training_views

    source, _ = _settings(data)
    if teacher_policy is None:
        inputs, batches, test = replay_jax.prepare(net, data)
    else:
        # Validate original boards, solver masks and draws before relabeling.
        base = dict(data)
        base.pop("augmentation", None)
        inputs, batches, test = replay_jax.prepare(net, base)
        policy = _teacher(teacher_policy, inputs[1])
        inputs = (*inputs[:2], policy, *inputs[3:])
        inputs, batches = training_views(data, inputs, batches)
    prepared, elapsed = replay_jax.prebatch(inputs, batches, source)
    return prepared, test, elapsed


def _check_batches(prepared, source):
    from training_record import PLANE_SHAPE, require_array

    separate = source != "roots"
    if len(prepared) != (5 if separate else 4) or prepared[0].ndim != 5:
        raise ValueError("student batch layout disagrees with value source")
    steps, rows = prepared[0].shape[:2]
    if steps < 1 or rows < 1:
        raise ValueError("empty student batches")
    shape = (steps, rows, *PLANE_SHAPE)
    require_array(prepared[0], shape, "float32", "student observations")
    require_array(prepared[1], (steps, rows, SLOTS), "bool", "legal mask")
    require_array(prepared[2], (steps, rows, SLOTS), "float32", "policy")
    require_array(prepared[3], (steps, rows), "float32", "values")
    if separate:
        require_array(prepared[4], shape, "float32", "value observations")
    return steps


@cache
def _programs(source, rate):
    import jax
    import jax.numpy as jnp
    from control_jax import adam

    update = adam(rate, checked=True, powi=True, controls=True)

    def start(params):
        zeros = jax.tree.map(jnp.zeros_like, params)
        return params, zeros, zeros, jnp.int32(0)

    def loss(params, examples):
        return objective(params, None, examples, source, combine=True)

    def step(state, row):
        examples, controls = row
        value, grads = jax.value_and_grad(loss)(state[0], examples)
        return update(state, value, grads, controls)

    def scan(state, rows):
        with jax.default_matmul_precision("highest"):
            return jax.lax.scan(step, state, rows)

    @jax.jit
    def whole(params, rows):
        return scan(start(params), rows)

    @jax.jit
    def reset(params):
        # Give the donated state independent storage for both moments and
        # keep the caller's parameters reusable across fits.
        return jax.tree.map(jnp.copy, start(params))

    return whole, reset, jax.jit(scan, donate_argnums=(0,))


def export(params):
    """Read finite f32 weights in Burn order outside the fit timer."""
    from replay_jax import flatten_device

    return flatten_device(params)


class Student:
    """Reuse one resident set of parameters, examples and global Adam controls."""

    def __init__(self, params, prepared, record, group_steps=None):
        import jax
        from control_groups import group_controls, split_groups
        from control_jax import adam_schedule

        if jax.config.jax_disable_jit:
            raise ValueError("student fits require JIT")
        source, rate = _settings(record)
        steps = _check_batches(prepared, source)
        width = steps if group_steps is None else group_steps
        if type(width) is not int or width < 1 or steps % width:
            raise ValueError("group_steps must be a positive divisor of the fit")
        if any(x.dtype != np.float32 for x in jax.tree.leaves(params)):
            raise ValueError("student parameters must be float32")
        devices = {
            d
            for x in jax.tree.leaves((params, prepared))
            if isinstance(x, jax.Array)
            for d in x.devices()
        }
        if len(devices) > 1:
            raise ValueError("student inputs must share one device")

        # The fourth control is always zero. Students have no target network.
        spec = {"steps": steps, "rate": rate, "sync": steps + 1}
        controls = group_controls(spec, adam_schedule(steps))
        groups = split_groups((prepared, controls), steps, width, False)
        resident = jax.device_put((params, groups), device=next(iter(devices), None))
        self._params, self._groups = jax.block_until_ready(resident)
        self._whole, self._reset, self._advance = _programs(source, rate)

    def _updates(self):
        # The next group donates the preceding state. A consumer can retain
        # losses, but must copy any intermediate weights before advancing.
        if len(self._groups) == 1:
            yield self._whole(self._params, self._groups[0])
            return
        state = self._reset(self._params)
        for group in self._groups:
            state, values = self._advance(state, group)
            yield state, values

    def trace(self):
        """Read host snapshots between groups in a single untimed fit."""
        import jax
        from training_record import finite, flatten

        for state, values in self._updates():
            params, losses = jax.device_get((state[0], values))
            yield flatten(params), finite(losses, "student group losses")

    def fit(self):
        """Return ready device parameters and every pre-update loss on the host."""
        import jax

        losses = []
        for state, values in self._updates():
            losses.append(values)
        # Fetch all loss buffers together. Flatten on the host to avoid
        # compiling another JAX program or waiting between groups.
        history = np.asarray(jax.device_get(losses)).reshape(-1)
        jax.block_until_ready(state)
        if not np.isfinite(history).all():
            raise ValueError("non-finite student loss or gradient")
        return state[0], history

    def first(self):
        """Audit the first update independently and return flat weights and loss."""
        import jax
        from training_record import finite, flatten

        one = jax.tree.map(lambda x: x[:1], self._groups[0])
        state, losses = self._whole(self._params, one)
        params, losses = jax.device_get((state[0], losses))
        return flatten(params), float(finite(losses, "first student loss")[0])
