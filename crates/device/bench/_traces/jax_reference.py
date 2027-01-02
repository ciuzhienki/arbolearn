"""Optional JAX and RLax comparators. Imported only for cross-library runs."""

import time
from importlib.metadata import version

import jax
import jax.numpy as jnp
import numpy as np
from _timing import jax_device, milliseconds

from .oracle import DECAY, GAMMA


def device_context(rlax, cuda):
    jax.config.update("jax_enable_x64", True)
    prefix = f"RLax {version('rlax')}, " if rlax else ""
    # The standalone off-policy runner chooses its Rust device from
    # JAX. All other callers explicitly choose the Rust backend first.
    device = jax.devices()[0] if cuda is ... else jax_device(jax, cuda)
    print(f"{prefix}JAX {jax.__version__} on {device}, f64, milliseconds", flush=True)
    return jax.default_device(device)


def _labels(q, mask):
    p = jax.nn.softmax(jnp.where(mask, q / 0.25, -jnp.inf), axis=-1)
    return q, p, (q * p).sum(axis=1)


def _actions(q, p, v, rewards, discounts, ids, slots, behavior):
    import rlax

    if ids is None:
        ids = jnp.arange(v.size, dtype=jnp.uint32).reshape(rewards.shape)
    slot = jnp.maximum(slots, 0)
    w = p[ids[:-1], slot]
    if behavior is not None:
        w = jnp.minimum(1.0, w / behavior)
    c = jnp.where(slots >= 0, 0.85 * w, 0.0)
    return jax.vmap(
        rlax.general_off_policy_returns_from_q_and_v, in_axes=1, out_axes=1
    )(q[ids[:-1], slot], v[ids], rewards, 0.97 * discounts, c)


def _states(
    q, p, v, rewards, discounts, ids, slots, behavior, cuts, bootstrap, *, centered
):
    import rlax

    del q
    if ids is None:
        ids = jnp.arange(v.size, dtype=jnp.uint32).reshape(rewards.shape)
    values = v[ids]
    following = jnp.where(cuts, bootstrap, jnp.roll(values, -1, axis=0))
    rho = p[ids, slots] / behavior
    decay = jnp.where(cuts, 0.0, 0.85)
    advantage = jax.vmap(rlax.vtrace, in_axes=1, out_axes=1)(
        values, following, rewards, 0.97 * discounts, rho, decay
    )
    return advantage if centered else values + advantage


def roots(source, *, state, centered):
    ready = jax.block_until_ready(jax.device_put(source))

    def lookup(*args):
        return _states(*args, centered=centered) if state else _actions(*args)

    compiled = jax.jit(lambda q, mask, *args: lookup(*_labels(q, mask), *args))
    labels = jax.block_until_ready(jax.jit(_labels)(*ready[:2]))
    reuse = jax.jit(lookup)
    expected = jax.device_get(compiled(*ready))
    return expected, [
        ("jax_steps_host", lambda: jax.device_get(compiled(*ready[:2], *source[2:]))),
        ("jax_ready_host", lambda: jax.device_get(compiled(*ready))),
        ("jax_ready", lambda: jax.block_until_ready(compiled(*ready))),
        ("jax_fixed_host", lambda: jax.device_get(reuse(*labels, *source[2:]))),
        ("jax_fixed_ready_host", lambda: jax.device_get(reuse(*labels, *ready[2:]))),
        ("jax_fixed_ready", lambda: jax.block_until_ready(reuse(*labels, *ready[2:]))),
    ]


def _state(on_policy, advantages, continuous):
    import rlax

    @jax.jit
    def compute(rewards, discounts, values, following, target, behavior, cuts):
        if advantages and on_policy:
            # RLax takes one more baseline than reward. Move a live time limit's final prediction into its reward before clearing its discount.
            d = discounts * 0.97
            if not continuous:
                rewards = jnp.where(cuts, rewards + d * following, rewards)
                d = jnp.where(cuts, 0.0, d)
            path = jnp.concatenate((values, following[-1:]), axis=0)
            return jax.vmap(
                rlax.truncated_generalized_advantage_estimation,
                in_axes=(1, 1, None, 1),
                out_axes=1,
            )(rewards, d, 0.85, path)
        ratio = jnp.ones_like(rewards) if on_policy else target / behavior
        decay = jnp.where(cuts, 0.0, 0.85)
        differences = jax.vmap(rlax.vtrace, in_axes=1, out_axes=1)(
            values, following, rewards, discounts * 0.97, ratio, decay
        )
        return differences if advantages else values + differences

    return compute


def states(host, *, on_policy, advantages, continuous):
    resident = jax.block_until_ready(jax.device_put(host))
    compiled = _state(on_policy, advantages, continuous)
    startup, expected = milliseconds(lambda: jax.device_get(compiled(*host)))
    return (
        startup,
        expected,
        [
            ("jax_host", lambda: jax.device_get(compiled(*host))),
            ("jax_ready", lambda: jax.device_get(compiled(*resident))),
            ("jax_resident", lambda: jax.block_until_ready(compiled(*resident))),
        ],
    )


def state_path(rewards, discounts, path, target, behavior, *, on_policy, advantages):
    """Consume T + 1 predictions with no intermediate reset."""
    compute = _state(on_policy, advantages, True)

    @jax.jit
    def compact(r, d, values, p, mu):
        cuts = jnp.zeros_like(r, dtype=bool).at[-1].set(True)
        return compute(r, d, values[:-1], values[1:], p, mu, cuts)

    return "jax_path", lambda: jax.device_get(
        compact(rewards, discounts, path, target, behavior)
    )


def boundary(v, following, r, d, p, decay):
    import rlax

    baseline = jnp.asarray(v[:, 0])
    delta = rlax.vtrace(
        baseline,
        jnp.asarray(following[:, 0]),
        jnp.asarray(r[:, 0]),
        jnp.asarray(0.5 * d[:, 0]),
        jnp.asarray(p[:, 0]),
        decay,
    )
    return np.asarray(baseline + delta)


def gae(r, d, decay, values):
    import rlax

    return np.asarray(
        rlax.truncated_generalized_advantage_estimation(
            jnp.array(r[:, 0]), jnp.array(d[:, 0]), decay, jnp.asarray(values)
        )
    )


def gather(labels, trajectory):
    policy, values = labels
    rewards, discounts, actions, behavior, roots, cuts, bootstrap = trajectory
    v = values[roots]
    rho = jnp.minimum(1.0, policy[roots, actions] / behavior)[..., None]
    future = jnp.where(cuts[..., None], bootstrap, jnp.roll(v, -1, axis=0))
    d = GAMMA * discounts[..., None]
    return v, rho * (rewards + d * future - v), rho * d * (~cuts[..., None])


def suffix(delta, scale, *, parallel):
    """Apply the same affine edges in serial or associative order."""

    def backup(tail, entry):
        error, coefficient = entry
        corrected = error + coefficient * tail
        return corrected, corrected

    # Compose a branch with the suffix on its right, as in Backup.then.
    def join(later, earlier):
        return earlier[0] + earlier[1] * later[0], earlier[1] * later[1]

    if parallel:
        result, _ = jax.lax.associative_scan(join, (delta, scale), reverse=True)
    else:
        _, result = jax.lax.scan(
            backup, jnp.zeros_like(delta[0]), (delta, scale), reverse=True
        )
    return result


def scan(edges, *, centered, parallel=False):
    v, delta, continuation = edges
    result = suffix(delta, DECAY * continuation, parallel=parallel)
    return result if centered else result + v


def decisions(labels, trajectory, *, centered, parallel):
    labels = jax.block_until_ready(jax.device_put(labels))
    resident = jax.block_until_ready(jax.device_put(trajectory))
    compiled = jax.jit(lambda p, t: scan(gather(p, t), centered=centered))
    prepared = jax.jit(lambda x: scan(x, centered=centered))
    edges = jax.block_until_ready(jax.jit(gather)(labels, resident))
    expected = jax.device_get(compiled(labels, resident))
    readers = [
        ("JAX-host", lambda: jax.device_get(compiled(labels, trajectory))),
        ("JAX-device", lambda: jax.device_get(compiled(labels, resident))),
        ("JAX-ready", lambda: jax.device_get(prepared(edges))),
    ]
    if parallel:
        prefix = jax.jit(
            lambda p, t: scan(gather(p, t), centered=centered, parallel=True)
        )
        suffix = jax.jit(lambda x: scan(x, centered=centered, parallel=True))
        readers.extend(
            [
                ("prefix-host", lambda: jax.device_get(prefix(labels, trajectory))),
                ("prefix-device", lambda: jax.device_get(prefix(labels, resident))),
                ("prefix-ready", lambda: jax.device_get(suffix(edges))),
            ]
        )
    return expected, readers


def _off_policy(retrace):
    import rlax

    def one(reward, discount, value, q, target, behavior):
        weight = jnp.minimum(1.0, target / behavior) if retrace else target
        return rlax.general_off_policy_returns_from_q_and_v(
            q, value, reward, 0.97 * discount, 0.85 * weight
        )

    return jax.jit(jax.vmap(one))


def weighted(reward, discount, value, q, weight):
    import rlax

    return rlax.general_off_policy_returns_from_q_and_v(
        q, value, reward, 0.97 * discount, 0.85 * weight
    )


def action_suffix(reward, discount, value, q, weight, *, parallel=True):
    c = DECAY * jnp.pad(weight, ((0, 1), (0, 0)))
    d = GAMMA * discount
    delta = reward + d * (value - c * jnp.pad(q, ((0, 1), (0, 0))))
    return suffix(delta, d * c, parallel=parallel)


def timed(apply, arrays, expected, repeat):
    inputs = jax.block_until_ready(jax.device_put(arrays))
    timings = []
    worst = 0.0
    for _ in range(repeat + 1):
        start = time.perf_counter()
        actual = jax.device_get(apply(*inputs))
        timings.append((time.perf_counter() - start) * 1000)
        np.testing.assert_allclose(
            actual, expected, atol=1e-12, rtol=0, equal_nan=False
        )
        worst = max(worst, np.max(np.abs(actual - expected)))
    return worst, timings[0], timings[1:]


by_time = jax.jit(jax.vmap(weighted, in_axes=1, out_axes=1))
prefix = jax.jit(action_suffix)


def off_policy(arrays, retrace, expected, repeat):
    err, first, warm = timed(_off_policy(retrace), arrays, expected, repeat)
    target, behavior = arrays[-2:]
    coeff = np.minimum(1.0, target / behavior) if retrace else target
    planes = tuple(np.ascontiguousarray(x.T) for x in (*arrays[:4], coeff))
    e2, _, serial = timed(by_time, planes, expected.T, repeat)
    e3, _, combined = timed(prefix, planes, expected.T, repeat)
    samples = {"RLax": warm, "time major": serial, "parallel": combined}
    return max(err, e2, e3), first, samples


def action_call(planes, retrace, *, ready, parallel=True):
    """Build just the requested input contract, including any preparation."""
    target, behavior = planes[-2:]
    if ready:
        coefficients = np.minimum(1.0, target / behavior) if retrace else target
        columns = jax.block_until_ready(jax.device_put((*planes[:4], coefficients)))
    else:
        columns = planes if retrace else planes[:5]

    @jax.jit
    def compute(r, d, v, q, pi, mu=None):
        weight = pi if mu is None else jnp.minimum(1.0, pi / mu)
        return action_suffix(r, d, v, q, weight, parallel=parallel)

    return lambda: jax.device_get(compute(*columns))


def action_scans(planes, retrace):
    """Time-major calls with fresh arrays or prepared coefficients and inputs."""
    return [
        ("jax prepared", action_call(planes, retrace, ready=True)),
        ("jax fresh", action_call(planes, retrace, ready=False)),
    ]


def off_policy_host(arrays, retrace):
    fresh = _off_policy(retrace)
    data = tuple(np.ascontiguousarray(x) for x in arrays)
    return "RLax fresh", lambda: jax.device_get(fresh(*data)).T


def cuda():
    return 0 if jax.devices()[0].platform == "gpu" else None


def _state_edges(
    on_policy, rewards, discounts, values, following, target, behavior, cuts
):
    rho = 1.0 if on_policy else jnp.minimum(1.0, target / behavior)
    d = GAMMA * discounts
    residual = rho * (rewards + d * following - values)
    return values, residual, jnp.where(cuts, 0.0, rho * d)


def state_scan(*, on_policy, advantages, parallel=False):
    """One compiled call from the original transition columns."""

    @jax.jit
    def run(*args):
        return scan(
            _state_edges(on_policy, *args), centered=advantages, parallel=parallel
        )

    return run


def prepared_state(*, advantages, parallel):
    """Leave only the suffix reduction and optional baseline addition in the call."""
    return jax.jit(lambda edges: scan(edges, centered=advantages, parallel=parallel))


def state_plan(host, *, on_policy, advantages, parallel):
    """Freeze importance weights, boundaries and TD errors outside the timer."""
    edges = jax.jit(lambda *x: _state_edges(on_policy, *x))(*host)
    edges = jax.block_until_ready(edges)
    compute = prepared_state(advantages=advantages, parallel=parallel)
    return lambda: jax.device_get(compute(edges))


def state_scans(host, *, on_policy, advantages, continuous):
    """Two orders for the same affine branch backups, with host output in all cases."""

    def build(*args):
        return _state_edges(on_policy, *args)

    ready = jax.block_until_ready(jax.device_put(host))
    edges = jax.block_until_ready(jax.jit(build)(*ready))
    path = None
    if continuous:
        r, d, v, following, pi, mu, _ = host
        path = r, d, np.concatenate((v, following[-1:])), pi, mu

    def readers(name, parallel):
        prepared = prepared_state(advantages=advantages, parallel=parallel)

        run = state_scan(on_policy=on_policy, advantages=advantages, parallel=parallel)

        @jax.jit
        def compact(r, d, v, pi, mu):
            return run(r, d, v[:-1], v[1:], pi, mu, jnp.zeros_like(r, dtype=bool))

        yield name + "_host", lambda: jax.device_get(run(*host))
        yield name + "_ready", lambda: jax.device_get(run(*ready))
        yield name + "_edges", lambda: jax.device_get(prepared(edges))
        if path is not None:
            # A final continuation multiplies an empty suffix, which is zero.
            yield name + "_path", lambda: jax.device_get(compact(*path))

    return [*readers("serial", False), *readers("prefix", True)]
