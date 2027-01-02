"""Independent f32 JAX control learner. Only the optional comparison imports JAX."""

import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from control_config import configure_jax, group_controls, resident_input, supports_pause
from control_groups import check_residency, deferred_losses, split_groups
from control_profiling import allocator_snapshot, host_profile, profiler, self_memory


def network(weights, inputs):
    w1, b1, w2, b2 = weights
    return jax.nn.relu(inputs @ w1 + b1) @ w2 + b2


def loss(weights, x, actions, labels):
    scores = network(weights, x)
    chosen = jnp.take_along_axis(scores, actions[:, None], axis=1)[:, 0]
    error = labels - chosen
    return jnp.where(jnp.abs(error) > 1.0, jnp.abs(error) - 0.5, 0.5 * error**2).mean()


def bootstrap(method, online, target, child, order, reward, discount, restore=None):
    # Ties follow legal order. Closed edges must ignore placeholder actions.
    if child.shape[0] == 0:
        return reward
    critic = network(target, child)
    legal = order >= 0
    slots = jnp.maximum(order, 0)
    payoffs = jnp.take_along_axis(critic, slots, axis=1)
    scores = payoffs
    if method == "double":
        scores = jnp.take_along_axis(network(online, child), slots, axis=1)
    # Check every legal payoff. Restore row order before discarding placeholders.
    invalid = legal & ~(jnp.isfinite(payoffs) & jnp.isfinite(scores))
    selected = jnp.argmax(jnp.where(legal, scores, -jnp.inf), axis=1, keepdims=True)
    estimate = jnp.take_along_axis(payoffs, selected, axis=1)[:, 0]
    invalid = jnp.any(invalid, axis=1) | ~jnp.any(legal, axis=1)
    estimate = jnp.where(invalid, jnp.nan, estimate)
    if restore is not None:
        estimate = estimate[restore]
    return jnp.where(discount != 0, reward + discount * estimate, reward)


def adam_schedule(steps):
    """Use f32 integer powers because subtraction amplifies errors in 0.999**n."""
    if not 0 < steps <= np.iinfo(np.int32).max:
        raise ValueError("invalid Adam schedule length")
    exponents = np.arange(1, steps + 1, dtype=np.int32)
    powers = np.ones((steps, 2), dtype=np.float32)
    factors = np.array([0.9, 0.999], dtype=np.float32)
    with np.errstate(under="ignore"):
        for _ in range(int(steps).bit_length()):
            odd = exponents & 1 != 0
            np.multiply(powers, factors, out=powers, where=odd[:, None])
            factors *= factors
            exponents >>= 1
    root = np.sqrt(np.float32(1) - powers[:, 1])
    scale = root / (np.float32(1) - powers[:, 0])
    return np.stack((root, scale), axis=-1)


def adam(rate, *, checked, powi, controls=False):
    """Carry Adam across resident groups and report invalid steps in the loss."""
    beta1, beta2 = jnp.float32(0.9), jnp.float32(0.999)

    def step(state, value, grads, schedule):
        params, first, second, n = state
        if controls:
            lr, scale, eps, _ = schedule
        elif powi:
            root, scale = schedule
        if checked:
            leaves = jax.tree.leaves(grads)
            finite = jnp.stack([jnp.all(jnp.isfinite(g * g)) for g in leaves])
            value = jnp.where(jnp.all(finite), value, jnp.nan)
        n = n + 1
        first = jax.tree.map(lambda m, g: beta1 * m + (1 - beta1) * g, first, grads)
        second = jax.tree.map(
            lambda v, g: beta2 * v + (1 - beta2) * (g * g), second, grads
        )
        if not powi:
            root = jnp.sqrt(1 - beta2**n)
            scale = root / (1 - beta1**n)
        if not controls:
            lr, eps = rate, 1e-5 * root
        params = jax.tree.map(
            lambda w, m, v: w - lr * ((m * scale) / (jnp.sqrt(v) + eps)),
            params,
            first,
            second,
        )
        if checked and rate > 1024:
            # Mirror burn/src/_adam/parameters.rs for risky f32 updates.
            leaves = jax.tree.leaves(params)
            finite = jnp.stack([jnp.all(jnp.isfinite(p)) for p in leaves])
            value = jnp.where(jnp.all(finite), value, jnp.nan)
        return (params, first, second, n), value

    return step


def updates(spec, *, checked, powi, controls=False):
    method, sync = spec["method"], spec["sync"]
    # Unreachable u64 sync periods need no int32 divisor.
    can_refresh = sync <= spec["steps"]
    update = adam(spec["rate"], checked=checked, powi=powi, controls=controls)

    def step(state, batch, *, refresh=None):
        params, target, first, second, n = state
        batch, schedule = batch if powi else (batch, None)
        x, actions, *fields = batch
        if method == "returns":
            (labels,) = fields
        else:
            labels = bootstrap(method, params, target, *fields)
        value, grads = jax.value_and_grad(loss)(params, x, actions, labels)
        state, value = update((params, first, second, n), value, grads, schedule)
        params, first, second, n = state
        if controls or (refresh is None and can_refresh):
            copy = schedule[3] != 0 if controls else n % sync == 0
            target = jax.tree.map(lambda w, t: jnp.where(copy, w, t), params, target)
        elif refresh:
            target = params
        return (params, target, first, second, n), value

    def start(weights):
        zeros = jax.tree.map(jnp.zeros_like, weights)
        return weights, weights, zeros, zeros, jnp.int32(0)

    return start, step


def trainer(spec, *, unroll=1, checked=False, static=False, powi=False, controls=False):
    width = spec.get("group_steps")
    defer = deferred_losses(spec, static=static)
    if controls and (width is None or not powi):
        raise ValueError("controls need grouped training and f32 Adam corrections")
    start, step = updates(spec, checked=checked, powi=powi, controls=controls)
    if width is not None and (
        static or unroll > width or spec.get("boundary", "fit") != "fit"
    ):
        raise ValueError("grouped training needs a scan per group")
    if width is not None and width != spec["steps"]:

        def owned_start(weights):
            # start repeats the input weights and zeros. Materialize each leaf once per timed fit so even the first scan can consume it.
            return jax.tree.map(jnp.copy, start(weights))

        def advance(state, rows):
            return jax.lax.scan(step, state, rows, unroll=unroll)

        # Avoid forwarded targets when static or copied at every step.
        donate = 1 < spec["sync"] <= spec["steps"]
        initialize = jax.jit(owned_start if donate else start)
        run = jax.jit(advance, donate_argnums=(0,)) if donate else jax.jit(advance)

        def train(weights, batches):
            state = initialize(weights)
            losses = []
            for group in batches:
                state, values = run(state, group)
                if not defer:
                    values = np.asarray(values)
                    jax.block_until_ready(state)
                    if not np.isfinite(values).all():
                        raise ValueError("non-finite training loss")
                losses.append(values)
            if defer:
                # Fetch the separate outputs together. Stack only on the host in fit_function and keep the optimizer on device.
                losses = jax.device_get(losses)
                jax.block_until_ready(state)
                if not all(np.isfinite(host).all() for host in losses):
                    raise ValueError("non-finite training loss")
            return state, losses
    elif spec.get("boundary", "fit") == "step":
        initialize = jax.jit(start)
        compiled = jax.jit(step)

        def train(weights, batches):
            # A compiled *update* at each host call. Match Burn's per-step completion and host loss read, even at the tail.
            state = initialize(weights)
            losses = []
            for batch in batches:
                state, loss = compiled(state, batch)
                scalar = float(np.asarray(loss))
                if not math.isfinite(scalar):
                    raise ValueError("non-finite training loss")
                losses.append(scalar)
                jax.block_until_ready(state)
            return state, losses
    elif static:

        @jax.jit
        def train(weights, batches):
            # Like a recorded graph, this specializes on each live row count and the target refresh schedule. Inputs stay dynamic. No transfer or host barrier separates the compiled updates.
            state = start(weights)
            losses = []
            for i, batch in enumerate(batches, start=1):
                state, value = step(state, batch, refresh=i % spec["sync"] == 0)
                losses.append(value)
            return state, jnp.stack(losses)
    else:

        @jax.jit
        def train(weights, batches):
            # A single group has no pause. Compile initialization with the scan and return all state, as in a complete fit.
            rows = batches[0] if width else batches
            return jax.lax.scan(step, start(weights), rows, unroll=unroll)

    return train


def unpack(w, inputs, hidden, actions):
    count = inputs * hidden
    start = count + hidden
    return (
        w[:count].reshape(inputs, hidden),
        w[count:start],
        w[start:-actions].reshape(hidden, actions),
        w[-actions:],
    )


def packed_trainer(train, weights):
    # Match the CUDA schedule's one upload and three downloads. Split input parameters and concatenate each output model inside the JIT.
    (inputs, hidden), actions = weights[0].shape, weights[-1].size

    @jax.jit
    def packed(flat, rows):
        initial = unpack(flat, inputs, hidden, actions)
        state, outputs = train(initial, rows)
        models = tuple(
            jnp.concatenate([part.ravel() for part in model]) for model in state[:2]
        )
        return models, outputs

    return packed


def fit_function(train, weights, batches, host_weights):
    if host_weights is None:

        def fit():
            state, losses = train(weights, batches)
            # Step and group boundaries already wait for state and losses.
            if isinstance(losses, list):
                return state, np.asarray(losses).reshape(-1)
            losses = np.asarray(losses)
            jax.block_until_ready(state)
            if not np.isfinite(losses).all():
                raise ValueError("non-finite training loss")
            return state, losses

    else:
        packed = packed_trainer(train, weights)

        def fit():
            state, losses = jax.device_get(
                packed(jax.device_put(host_weights), batches)
            )
            if not np.isfinite(losses).all():
                raise ValueError("non-finite training loss")
            return state, losses

    return fit


def successors(x, order, children, reward, discount, compact):
    """Keep the original action order. A scan needs one static row count."""
    if compact:
        live = discount != 0
        rows, cols = np.nonzero(live)
        counts = np.count_nonzero(live, axis=1)
        limit = int(counts.max())
        if limit < children.shape[1]:
            index = np.zeros_like(children)
            packed = np.zeros((children.shape[0], limit), dtype=children.dtype)
            ranks = np.arange(len(rows)) - (counts.cumsum() - counts)[rows]
            packed[rows, ranks] = children[rows, cols]
            index[rows, cols] = ranks
            return x[packed], order[packed], reward, discount, index
    return x[children], order[children], reward, discount


def prepare(record):
    check_residency(record)
    data = record["problem"]
    spec = data["spec"]
    rows, width = spec["steps"], spec["batch"]
    x = np.asarray(data["features"], dtype=np.float32)
    actions = max(max(legal, default=-1) for legal in data["legal"]) + 1
    h = spec["hidden"]
    w = np.asarray(record["weights"], dtype=np.float32)
    weights = unpack(w, x.shape[1], h, actions)
    order = np.full((len(x), actions), -1, dtype=np.int32)
    for i, legal in enumerate(data["legal"]):
        order[i, : len(legal)] = legal

    def column(name, dtype):
        return np.asarray([s[name] for s in data["samples"]], dtype=dtype).reshape(
            rows, width
        )

    current = column("state", np.int32)
    samples = x[current], column("action", np.int32)
    stepwise = spec.get("boundary", "fit") == "step"
    if (stepwise or "group_steps" in spec) and (
        record.get("model_transfer")
        or not supports_pause(
            spec.get("engine", "burn"),
            record.get("backend"),
            grouped="group_steps" in spec,
        )
    ):
        raise ValueError("expected a resident learner that can pause")
    by_step = stepwise or record.get("jax_static", False)
    if spec["method"] == "returns":
        batches = samples + (column("target", np.float32),)
        if by_step:
            batches = tuple(zip(*batches, strict=True))
    else:
        children = column("next", np.int32)
        reward = column("reward", np.float32)
        discount = column("discount", np.float32)
        compact = record.get("jax_compact", False)
        if by_step:
            # Different shapes are permitted at this boundary. The warmup runs the entire replay, including every encountered shape.
            def step(i):
                s = slice(i, i + 1)
                fields = successors(
                    x, order, children[s], reward[s], discount[s], compact
                )
                return samples[0][i], samples[1][i], *(field[0] for field in fields)

            batches = tuple(step(i) for i in range(rows))
        else:
            batches = samples + successors(
                x, order, children, reward, discount, compact
            )
    if record.get("jax_powi", False):
        schedule = adam_schedule(rows)
        if record.get("jax_controls"):
            schedule = group_controls(spec, schedule)
        batches = (
            tuple(zip(batches, schedule, strict=True))
            if by_step
            else (batches, schedule)
        )
    if (group := spec.get("group_steps")) is not None:
        batches = split_groups(batches, rows, group, by_step)
    live = np.asarray(data["live"])
    evaluation = x[live]
    legal = [data["legal"][s] for s in live]
    if resident_input(spec.get("inference", "resident")):
        evaluation = jax.block_until_ready(jax.device_put(evaluation))
    host_weights = w if record.get("model_transfer") else None
    weights, batches = jax.block_until_ready(jax.device_put((weights, batches)))
    return (weights, batches, evaluation, host_weights), legal


infer = jax.jit(network)


def emit(message):
    print(json.dumps(message, allow_nan=False), flush=True)


def main():
    record = json.loads(input())
    configure_jax(jax, cpu_async=record.get("jax_cpu_async"))
    start = time.perf_counter_ns()
    (weights, batches, evaluation, host_weights), legal = prepare(record)
    train = trainer(
        record["problem"]["spec"],
        unroll=record.get("jax_unroll", 1),
        static=record.get("jax_static", False),
        powi=record.get("jax_powi", False),
        controls=record.get("jax_controls", False),
        checked=record.get("build", {}).get("checked_gradients", False),
    )
    fit = fit_function(train, weights, batches, host_weights)
    emit(
        {
            "setup_ns": time.perf_counter_ns() - start,
            "jax": jax.__version__,
            "host_memory": sys.platform.startswith("linux"),
            "jax_controls": record.get("jax_controls", False),
            "defer_losses": record["problem"]["spec"].get("defer_losses", False),
            "backend": jax.default_backend(),
            "jax_cpu_async": (
                jax.config.values.get("jax_cpu_enable_async_dispatch")
                if jax.default_backend() == "cpu"
                else None
            ),
        }
    )
    for line in sys.stdin:
        request = json.loads(line)
        if request == "hlo":
            # Only a whole resident fit maps directly to this executable.
            if (
                host_weights is not None
                or record["problem"]["spec"]["boundary"] != "fit"
                or "group_steps" in record["problem"]["spec"]
            ):
                raise ValueError("HLO inspection needs one resident fit")
            emit({"text": train.lower(weights, batches).compile().as_text()})
            continue
        if request == "verify":
            state, _ = fit()
            online, target = jax.device_get(state[:2])

            def flatten(model):
                if host_weights is not None:
                    return model.tolist()
                return np.concatenate([value.ravel() for value in model]).tolist()

            emit({"online": flatten(online), "target": flatten(target)})
            del state, online, target, _
            continue
        if request == "host_memory":
            emit(self_memory())
            continue
        if request == "memory":
            emit({"allocator": allocator_snapshot(jax.devices()[0].memory_stats())})
            continue
        ((operation, count),) = request.items()
        stop = sample = None
        if operation in ("profile_train", "profile_infer"):
            stop, sample = (
                host_profile() if "MCTS_BENCH_PROFILE" in os.environ else profiler()
            )
            operation = operation.removeprefix("profile_")
        if operation not in ("train", "infer") or count < 1:
            raise ValueError("invalid request")
        samples = []
        for _ in range(count):
            last = None  # Release the previous optimizer before timing this fit.
            start = time.perf_counter_ns()
            if operation == "train":
                state, losses = fit()
                samples.append(time.perf_counter_ns() - start)
                last = (state, losses)
                del state, losses
            else:
                inputs = (
                    jax.device_put(evaluation)
                    if isinstance(evaluation, np.ndarray)
                    else evaluation
                )
                predictions = np.asarray(infer(weights, inputs))
                samples.append(time.perf_counter_ns() - start)
                last = predictions
                del inputs, predictions
            if sample is not None:
                sample(len(samples))
        if stop is not None:
            stop()
        if operation == "train":
            online = last[0][0]
            if host_weights is not None:
                online = unpack(online, *weights[0].shape, weights[-1].size)
            predictions = np.asarray(infer(online, evaluation))
            del online
        else:
            predictions = last
        values = [
            row[slots].tolist() for row, slots in zip(predictions, legal, strict=True)
        ]
        losses = last[1].tolist() if operation == "train" else []
        # The controller may sample memory as soon as it receives the reply.
        # Drop device outputs before publishing the detached host values.
        del last, predictions
        emit({"times_ns": samples, "values": values, "losses": losses})
        del losses


if __name__ == "__main__":
    main()
