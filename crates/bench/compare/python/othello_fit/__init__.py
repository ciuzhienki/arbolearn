"""JAX reference network and Adam updates. No board engine required.

Keep JAX imports local so the resident and paired reports work with NumPy
alone. Benchmark drivers import JAX before timing compilation or execution.
"""

from functools import cache

import numpy as np

# All 64 squares and a pass.
SLOTS = 65


def initialize(width, blocks, seed=2026):
    import jax

    keys = iter(jax.random.split(jax.random.key(seed), 3 + 2 * blocks))

    def kernel(channels):
        return (
            jax.random.normal(next(keys), (3, 3, channels, width))
            * (2 / (9 * channels)) ** 0.5
        )

    def head(size):
        inputs = 64 * width
        return jax.random.normal(next(keys), (inputs, size)) / inputs**0.5

    return (
        kernel(2),
        [(kernel(width), kernel(width)) for _ in range(blocks)],
        head(SLOTS),
        head(1),
    )


def _features(params, observation, activation):
    import jax
    import jax.numpy as jnp
    from jax import lax

    def conv(x, weight):
        return lax.conv_general_dilated(
            x, weight, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )

    stem, blocks, _, _ = params
    relu = jax.nn.relu if activation is None else activation
    x = relu(conv(observation.astype(jnp.float32), stem))
    for first, second in blocks:
        x = relu(x + 0.5 * conv(relu(conv(x, first)), second))
    return x.reshape(x.shape[0], -1)


def _forward(
    params,
    observation,
    policy_head,
    value_input=None,
    include_roots=False,
    *,
    activation=None,
):
    import jax.numpy as jnp

    _, _, policy, value = params
    if value_input is None:
        features = value_features = _features(params, observation, activation)
    else:
        combined = _features(
            params, jnp.concatenate((observation, value_input)), activation
        )
        n = observation.shape[0]
        features = combined[:n]
        value_features = combined if include_roots else combined[n:]
    logits = features @ policy if policy_head else None
    return logits, jnp.tanh((value_features @ value)[:, 0])


def predict(params, observation, legal, *, value_input=None, include_roots=False):
    """Optionally share the convolution batch across independent policy and value rows."""
    import jax.numpy as jnp

    logits, values = _forward(
        params, observation, legal is not None, value_input, include_roots
    )
    if legal is not None:
        logits = jnp.where(legal, logits, jnp.finfo(jnp.float32).min)
    return logits, values


def _policy_loss(logits, legal, policy):
    import jax
    import jax.numpy as jnp

    # A legal log probability can be -inf even when every logit is finite.
    # Validate the unmasked head, then skip zero-mass terms in the product.
    valid = jnp.isfinite(logits).all(-1) & legal.any(-1)
    valid &= (legal | (policy == 0)).all(-1)
    scores = jnp.where(legal, logits, -jnp.inf)
    log_p = jax.nn.log_softmax(jnp.where(valid[..., None], scores, 0))
    ce = -(policy * jnp.where(policy == 0, 0, log_p)).sum(-1)
    return jnp.where(valid, ce, jnp.nan)


def examples(data, indices, value_source):
    """Gather one batch or an entire schedule with the same head pairing."""
    import jax.numpy as jnp

    p, v = indices
    obs, legal, policy = (x[p] for x in data[:3])
    split = value_source in ("children", "tree", "separate")
    if len(data) not in (5, 6) or (len(data) == 6 and not split):
        raise ValueError("root weighting requires separate value examples")
    batch = (obs.astype(jnp.float32), legal, policy, data[4][v])
    if split:
        batch += (data[3][v].astype(jnp.float32),)
    if len(data) == 6:
        labels, weight = data[5]
        batch += (labels[p], jnp.broadcast_to(weight, p.shape[:-1]))
    return batch


def objective(weights, data, indices, value_source, *, combine=False, activation=None):
    """Use independent draws for the two heads. Root labels follow policy rows."""
    batch = indices if data is None else examples(data, indices, value_source)
    obs, legal, policy, value = batch[:4]
    mixed = len(batch) == 7
    split = len(batch) > 4
    if combine and split:
        logits, predictions = _forward(
            weights, obs, True, batch[4], mixed, activation=activation
        )
        if mixed:
            n = obs.shape[0]
            roots, predictions = predictions[:n], predictions[n:]
    else:
        logits, roots = _forward(weights, obs, True, activation=activation)
        predictions = roots
        if split:
            _, predictions = _forward(weights, batch[4], False, activation=activation)
    ce = _policy_loss(logits, legal, policy)
    error = (predictions - value) ** 2
    if mixed:
        labels, weight = batch[5:]
        error = weight * (roots - labels) ** 2 + (1 - weight) * error
    return (ce + error).mean()


@cache
def _updates(
    value_source, epsilon, rates=None, samples=None, *, combine=False, policy_decay=0.0
):
    """Build the Adam step used by the scan and the optional dispatch benchmark."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.example_libraries import optimizers

    # Keep the original experiments on their own Adam defaults. The cross-backend replay reads Burn's epsilon from the training record.
    kwargs = {} if epsilon is None else {"eps": epsilon}
    rate = 0.001
    if rates is not None:
        with np.errstate(over="ignore", under="ignore"):
            values = np.asarray(rates, dtype=np.float32)
        if values.ndim != 1 or not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("learning rates must be positive and finite in float32")
        schedule = jnp.asarray(values)
        rate = schedule.__getitem__
    if policy_decay != 0:
        with np.errstate(over="ignore", under="ignore"):
            decay = np.float32(policy_decay)
            steps = values if rates is not None else np.float32(rate)
            if not np.isfinite(decay) or decay <= 0 or np.any(steps * decay > 1):
                raise ValueError(
                    "invalid float32 policy decay or learning rate product"
                )
    init, update, parameters = optimizers.adam(rate, **kwargs)

    def loss(weights, data, indices):
        return objective(weights, data, indices, value_source, combine=combine)

    def step(carry, data, indices):
        count, state = carry
        weights = parameters(state)
        value, grad = jax.value_and_grad(loss)(weights, data, indices)
        updated = update(count, grad, state)
        if policy_decay != 0:
            # The two moments track loss gradients only. Apply shrinkage to
            # the policy matrix after Adam and before any tail averaging.
            stem, blocks, policy, head = optimizers.unpack_optimizer_state(updated)
            w, m, v = policy.subtree
            step_rate = rate(count) if rates is not None else np.float32(rate)
            w = w - (step_rate * decay) * weights[2]
            policy = optimizers.JoinPoint((w, m, v))
            updated = optimizers.pack_optimizer_state((stem, blocks, policy, head))
        return (count + 1, updated), value

    if samples is None or sum(samples) == 1:
        return init, step, parameters

    # Carry one sum alongside Adam. Only the exported parameters are
    # averaged. The gradient still uses the live state at every step.
    include = jnp.asarray(samples)
    count = sum(samples)

    def initialize_sum(weights):
        return init(weights), jax.tree.map(jnp.zeros_like, weights)

    def accumulate(carry, data, indices):
        i, (live, total) = carry
        (n, updated), value = step((i, live), data, indices)

        def add(running):
            return jax.tree.map(jnp.add, running, parameters(updated))

        total = lax.cond(include[i], add, lambda x: x, total)
        return (n, (updated, total)), value

    def averaged(state):
        return jax.tree.map(lambda x: x / count, state[1])

    return initialize_sum, accumulate, averaged


def _check_schedule(batches, rates, samples):
    # An out-of-range gather can repeat the final rate silently.
    if rates is not None and len(rates) != len(batches[0]):
        raise ValueError("one learning rate required per update")
    if samples is not None and len(samples) != len(batches[0]):
        raise ValueError("one averaging flag required per update")


@cache
def _trainer(
    value_source,
    epsilon=None,
    rates=None,
    samples=None,
    *,
    combine=False,
    policy_decay=0.0,
):
    """Share one compiled training loop across policy targets and initializations."""
    import jax
    from jax import lax

    init, step, parameters = _updates(
        value_source,
        epsilon,
        rates,
        samples,
        combine=combine,
        policy_decay=policy_decay,
    )

    @jax.jit
    def train(state, data, batches):
        _check_schedule(batches, rates, samples)

        def body(carry, indices):
            return step(carry, data, indices)

        (_, state), losses = lax.scan(body, (0, state), batches)
        return parameters(state), losses

    return init, train
