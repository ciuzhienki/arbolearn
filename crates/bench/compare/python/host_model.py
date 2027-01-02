"""Device-resident Othello states and the pipe protocol of the Rust ModelSearch driver.

Only the device functions import JAX and Pgx, so a NumPy evaluator can share the protocol.
"""

import time
from typing import NamedTuple

import numpy as np

# 64 squares and a pass, as in crates/bench/runner/src/bin/recurrent.rs.
SLOTS = 65


def pack(prediction):
    """Keep zero priors legal. The value is always from player zero's perspective."""
    import jax.numpy as jnp

    weights = jnp.where(prediction.legal, prediction.priors, -1)
    return jnp.concatenate(
        (prediction.player[:, None], prediction.value[:, :1], weights), axis=1
    ).astype(jnp.float32)


def _store(pool, params, state, start):
    import jax
    import neural_bench as neural
    from jax import lax

    def update(array, values):
        return lax.dynamic_update_slice_in_dim(array, values, start, axis=0)

    return jax.tree.map(update, pool, state), pack(neural.prediction(params, state))


def _init(pool, params, state):
    return _store(pool, params, state, 0)


def _advance(pool, params, requests, start):
    import jax
    import jax.numpy as jnp
    import othello_net as net

    handles, actions = requests.T
    parents = jax.tree.map(lambda x: x[handles], pool)
    valid = (
        (handles >= 0)
        & (handles < start)
        & (actions >= 0)
        & (actions < SLOTS)
        & ~parents.terminated
        & parents.legal_action_mask[jnp.arange(actions.size), actions]
    )
    children = net.STEP(parents, actions)
    pool, result = _store(pool, params, children, start)
    # Rust rejects a negative mover, so validation needs no extra device transfer.
    return pool, jnp.where(valid[:, None], result, -1.0)


class Resident:
    """Reuse a donated pool. Only integer handles and network rows cross the pipe."""

    def __init__(self, params, roots, budget, rows):
        import jax
        import jax.numpy as jnp

        # Load Pgx here. A first import while tracing could keep tracers in its constants.
        import othello_net  # noqa: F401

        self.params = params
        self.batch = len(roots.current_player)
        self.capacity = self.batch * (budget + 1)
        self.requests = np.empty((rows, 2), dtype=np.int32)
        # The last padded update must fit without shifting its start to the left.
        size = self.capacity + rows - 1
        self.pool = jax.tree.map(
            lambda x: jnp.zeros((size, *x.shape[1:]), x.dtype), roots
        )
        self.pool_bytes = sum(x.nbytes for x in jax.tree.leaves(self.pool))
        self.initial = (
            jax.jit(_init, donate_argnums=(0,))
            .lower(self.pool, params, roots)
            .compile()
        )
        self.recurrent = (
            jax.jit(_advance, donate_argnums=(0,))
            .lower(self.pool, params, self.requests, np.int32(self.batch))
            .compile()
        )
        self.used = 0

    @property
    def temp_bytes(self):
        return getattr(self.recurrent.memory_analysis(), "temp_size_in_bytes", None)

    def start(self, roots):
        self.used = self.batch
        self.pool, result = self.initial(self.pool, self.params, roots)
        return np.asarray(result, dtype="<f4")

    def step(self, requests):
        count = len(requests)
        if not 0 < count <= len(self.requests) or self.used + count > self.capacity:
            raise ValueError("recurrent request exceeds the state pool or batch limit")
        self.requests[:count] = requests
        self.requests[count:] = requests[0]
        self.pool, result = self.recurrent(
            self.pool, self.params, self.requests, np.int32(self.used)
        )
        # Ignore the padding. The next write will replace those slots.
        self.used += count
        return np.asarray(result, dtype="<f4")[:count]


class Sample(NamedTuple):
    elapsed: float
    inference: float
    calls: int
    rows: int
    actions: np.ndarray
    visits: np.ndarray


def read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"driver sent {len(data)} bytes, expected {size}")
    return data


def exchange(driver, device, roots):
    """Run a complete group. Timings include both pipe directions and all transfers."""
    start = time.perf_counter()
    initial = device.start(roots)
    inference = time.perf_counter() - start
    driver.stdin.write(initial.tobytes())
    driver.stdin.flush()
    calls = 0
    while count := int.from_bytes(read(driver.stdout, 4), "little"):
        if count > len(device.requests):
            raise ValueError(f"driver requested too many rows ({count})")
        requests = np.frombuffer(read(driver.stdout, count * 8), "<i4").reshape(
            count, 2
        )
        before = time.perf_counter()
        predictions = device.step(requests)
        inference += time.perf_counter() - before
        driver.stdin.write(predictions.tobytes())
        driver.stdin.flush()
        calls += 1
    data = read(driver.stdout, device.batch * (SLOTS + 1) * 4)
    elapsed = time.perf_counter() - start
    output = np.frombuffer(data, "<u4").reshape(device.batch, SLOTS + 1)
    return Sample(
        elapsed,
        inference,
        calls,
        device.used - device.batch,
        output[:, 0],
        output[:, 1:],
    )
