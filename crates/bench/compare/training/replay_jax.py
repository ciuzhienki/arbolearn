"""Repeat a recorded Burn fit in JAX, with the boards rebuilt by Pgx."""

import json
import statistics
import time
from contextlib import nullcontext

import burn_net
import jax
import jax.numpy as jnp
import numpy as np
import training_objective as objective
from othello_fit import _check_schedule, examples
from replay import average_mask, refit_rates, write_warm
from replay_metrics import FitHistory, loss_window, report_losses, report_objective
from training_record import (
    BATCH,
    check_batches,
    check_child_split,
    check_features,
    check_split,
    check_value_split,
    emit,
    finite,
    flatten,
    load,
    load_weights,
    policy_target,
    record_summary,
    report_choices,
    report_data,
    report_error,
    report_times,
    require_array,
    require_equal,
    training_count,
    training_views,
)

__all__ = [
    "BATCH",
    "FitHistory",
    "audit_step",
    "flatten",
    "flatten_device",
    "load",
    "load_device_weights",
    "prebatch",
    "prepare",
    "profile_dispatch",
    "report_holdout",
    "report_losses",
    "report_objective",
    "run",
    "timed_fits",
]


def prepare(net, data, **objective_args):
    """Rebuild every array with Pgx and require agreement with the Rust export."""
    split = training_count(data)
    positions, source = data["positions"], data["source"]
    count = len(positions)

    # This call also checks every move and legal set.
    roots, optimal, scores = net.dataset(positions)
    legal = roots.legal_action_mask
    require_array(legal, (count, net.SLOTS), "bool", "legal mask")
    require_array(scores, (count, net.SLOTS), "float32", "scores")
    features = check_features(data["features"], roots.observation, "features")
    check_split(features, split)

    train_roots = jax.tree.map(lambda x: x[:split], roots)
    mask = optimal[:split].astype(jnp.float32)
    target = mask / mask.sum(-1, keepdims=True)
    require_array(target, (split, net.SLOTS), "float32", "policy target")
    host_scores, host_legal = jax.device_get((scores[:split], legal))
    expected = policy_target(host_scores, host_legal[:split])
    if not np.allclose(finite(target, "policy target"), expected, rtol=0, atol=1e-6):
        raise ValueError("policy target is not a normalized optimal mask")

    # Validate the original mask even if the student learns a smoother policy.
    root_values = None
    if objective_args:
        policy, root_values = objective.labels(
            host_scores, host_legal[:split], **objective_args
        )
        target = jnp.asarray(policy, dtype=jnp.float32)

    children, child_values = net.value_examples(roots, scores, "children")
    widths = host_legal.sum(-1).tolist()
    boundary = check_child_split(features, children, split, widths)
    if "value_positions" in data:
        extra, _, outcomes = net.dataset(data["value_positions"])
        value_obs, values = net.value_examples(extra, outcomes, "roots")
        check_value_split(value_obs, roots.observation, children)
    elif source == "children":
        value_obs, values = children[:boundary], child_values[:boundary]
    else:
        value_obs, values = net.value_examples(train_roots, scores[:split], "roots")
    if source == "tree":
        value_obs = jnp.concatenate((value_obs, children[:boundary]))
        values = jnp.concatenate((values, child_values[:boundary]))
    examples = len(values)
    require_array(values, (examples,), "float32", "value target")
    check_features(data["value_features"], value_obs, "value_features")
    labels = burn_net._float32_array(data["value_labels"], (examples,), "value_labels")
    require_equal(labels, finite(values, "value target"), "value_labels")

    policy_rows, value_rows = check_batches(data, split, examples)
    report_data(data, split, examples, (policy_rows, value_rows))
    mix = objective_args.get("root_value_weight")
    values = objective.single_values(data, values, root_values, mix)
    inputs = (train_roots.observation, legal[:split], target, value_obs, values)
    inputs, batches = training_views(data, inputs, (policy_rows, value_rows))
    inputs = tuple(jnp.asarray(x) for x in inputs)
    if mix is not None:
        labels = objective.value_rows(data, policy_rows, root_values)
        weight = jnp.asarray(mix, jnp.float32)
        inputs += ((jnp.asarray(labels), weight),)
    batches = tuple(jnp.asarray(x) for x in batches)
    test = tuple(x[split:] for x in (roots.observation, legal, scores))
    return inputs, batches, test


def flatten_device(params):
    return flatten(jax.device_get(params))


def load_device_weights(data, key):
    return load_weights(data, key, burn_net.parameters, flatten_device)


def _stepwise(net, source, batches, epsilon, rates, samples, combine, policy_decay):
    """Prepare indices once, as for a packed scan. Keep loss reads outside each step."""
    _check_schedule(batches, rates, samples)
    init, update, parameters = net._updates(
        source, epsilon, rates, samples, combine=combine, policy_decay=policy_decay
    )
    run_step = jax.jit(update)
    rows = list(zip(*batches, strict=True))
    start = jnp.asarray(0)
    jax.block_until_ready((start, rows))

    def run(state, inputs, *, read=False):
        carry = start, state
        history = []
        for indices in rows:
            carry, value = run_step(carry, inputs, indices)
            history.append(float(value) if read else value)
        return parameters(carry[1]), history

    return init, run


_prepare = jax.jit(examples, static_argnums=(2,))


def prebatch(inputs, batches, source):
    """Materialize the same examples as the indexed step, outside its timer."""
    jax.block_until_ready((inputs, batches))
    start = time.perf_counter()
    prepared = jax.block_until_ready(_prepare(inputs, batches, source))
    elapsed = (time.perf_counter() - start) * 1000
    return prepared, elapsed


@jax.jit
def _valid(parameters):
    checks = [jnp.isfinite(x).all() for x in jax.tree.leaves(parameters)]
    return jnp.stack(checks).all()


def timed_fits(
    net,
    source,
    params,
    inputs,
    batches,
    repeats,
    epsilon,
    rates=None,
    samples=None,
    *,
    combine=False,
    policy_decay=0.0,
    time_host=False,
    time_loss=False,
    stepwise=False,
):
    """Yield each elapsed time and host result. The first includes compilation."""
    if time_host and time_loss:
        raise ValueError("choose one fit timing boundary")
    if stepwise:
        init, train = _stepwise(
            net, source, batches, epsilon, rates, samples, combine, policy_decay
        )
    else:
        init, train = net._trainer(
            source, epsilon, rates, samples, combine=combine, policy_decay=policy_decay
        )
    if time_host:
        host = jax.device_get(params)
        jax.block_until_ready((inputs, batches))
    for _ in range(repeats):
        if not time_host:
            state = init(params)
            jax.block_until_ready((state, inputs, batches))
        start = time.perf_counter()
        if time_host:
            state = init(jax.device_put(host))
        result = train(state, inputs) if stepwise else train(state, inputs, batches)
        if time_host:
            params_out, history = jax.device_get(result)
        elif time_loss:
            # The Rust device checkpoint also validates the trained model
            # and returns every batch loss. Weight export is a later audit.
            ok, history = jax.device_get((_valid(result[0]), result[1]))
            if not ok:
                raise ValueError("non-finite JAX checkpoint")
            history = finite(history, "JAX losses")
        else:
            jax.block_until_ready(result)
        elapsed = (time.perf_counter() - start) * 1000
        # Audit after stopping the timer. Keeping every device model alive
        # would charge later trials for all of their predecessors.
        if not time_host:
            params_out = jax.device_get(result[0])
            if not time_loss:
                history = jax.device_get(result[1])
        del state, result
        if stepwise:
            history = np.asarray(history, dtype=np.float32)
        yield elapsed, params_out, history


def profile_dispatch(
    net,
    source,
    params,
    inputs,
    batches,
    repeats,
    epsilon,
    fit,
    rates=None,
    samples=None,
    *,
    combine=False,
    policy_decay=0.0,
):
    """Rotate three warm paths over identical device data, steps, and initial Adam states."""
    init, train = net._trainer(
        source, epsilon, rates, samples, combine=combine, policy_decay=policy_decay
    )
    _, steps = _stepwise(
        net, source, batches, epsilon, rates, samples, combine, policy_decay
    )
    modes = ["scan", "step", "read"]
    durations = {mode: [] for mode in modes}
    weights, losses = fit
    errors = {mode: (0.0, 0.0) for mode in modes}
    for run in range(repeats):
        for mode in modes:
            state = init(params)
            jax.block_until_ready((state, inputs, batches))
            start = time.perf_counter()
            if mode == "scan":
                result = train(state, inputs, batches)
            else:
                result = steps(state, inputs, read=mode == "read")
            jax.block_until_ready(result)
            duration = (time.perf_counter() - start) * 1000
            if run:
                durations[mode].append(duration)
            observed = finite(np.asarray(jax.device_get(result[1]), np.float32), "loss")
            require_array(observed, losses.shape, "float32", "profile losses")
            dw, dl = errors[mode]
            errors[mode] = (
                max(dw, np.abs(flatten_device(result[0]) - weights).max()),
                max(dl, np.abs(observed - losses).max()),
            )
            del state, result
        modes = modes[1:] + modes[:1]
    for name, times in durations.items():
        emit(
            **{
                f"profile_{name}_ms": statistics.median(times),
                f"profile_{name}_weights_delta": errors[name][0],
                f"profile_{name}_loss_delta": errors[name][1],
            }
        )


def audit_step(net, source, initial, inputs, batches, epsilon, combine):
    """Replay the recorded first update after timing the full fits."""
    init, train = net._trainer(source, epsilon, combine=combine)
    stepped, _ = train(init(initial), inputs, tuple(rows[:1] for rows in batches))
    return flatten_device(stepped)


def report_holdout(net, models, test):
    observation, legal, scores = test
    host_scores, host_legal = np.asarray(scores), np.asarray(legal)
    predict, chosen = jax.jit(net.predict), []
    # Check every output before the real mask can hide an invalid logit.
    all_slots = jnp.ones_like(legal)
    for name, params in models.items():
        logits, values = jax.device_get(predict(params, observation, all_slots))
        moves = burn_net.best_moves(np.column_stack((logits, values)), host_legal)
        report_choices(name, moves, host_scores, host_legal)
        chosen.append(moves)
    same = chosen[0] == chosen[1]
    emit(
        holdout_action_agreement=int(same.sum()),
        holdout_action_agreement_rate=same.mean(),
    )


def run(args):
    if args.device == "cpu":
        jax.config.update("jax_platforms", "cpu")
    device = jax.devices()[0]
    if device.platform != args.device:
        raise SystemExit(f"requested {args.device}, got {device.platform}")
    # Pgx can create arrays on import, so select the platform first.
    import othello_net as net

    data = load(args.file)
    epsilon = None if args.adam_default else data["epsilon"]
    emit(
        adam_epsilon="jax_default" if epsilon is None else epsilon,
        jax=jax.__version__,
        device=device.device_kind,
        precision=args.precision,
        jax_convolution_batches="combined" if args.combine else "separate",
        jax_dispatch="step" if args.stepwise else "scan",
        jax_fit_timer="host"
        if args.time_host
        else "checkpoint"
        if args.time_loss
        else "device",
        jax_batches="prepared" if args.prebatch else "indexed",
        width=data["width"],
        blocks=data["blocks"],
    )
    burn_times = burn_net._validate_times(data["ms"])
    # Only the initialization belongs on the device during the fits. Rust
    # checkpoints are host comparisons and holdout inputs after timing.
    initial = load_device_weights(data, "weights")[0]
    burn_first = load_weights(data, "first")[1]
    burn_final, burn_flat = load_weights(data, "final")
    objective_args = objective.parameters(args)
    inputs, batches, test = prepare(net, data, **objective_args)
    steps, source = len(batches[0]), data["source"]
    training = len(data["positions"]) - data["holdout"]
    window = loss_window(training, steps)
    burn_losses = burn_net._float32_array(data["losses"], (steps,), "losses")

    rates = refit_rates(steps, data["rate"], args.peak_rate, args.warmup, args.cosine)
    if args.peak_rate or args.warmup:
        emit(peak_rate=args.peak_rate or data["rate"], warmup_updates=args.warmup or 0)
    if args.cosine is not None:
        count, end = args.cosine
        emit(cosine_updates=count, final_rate=end)
    samples = None
    if args.average:
        samples = average_mask(steps, *args.average)
        emit(averaged_updates=sum(samples), interval=args.average[1])
    if args.policy_decay is not None:
        emit(policy_decay=args.policy_decay)
    highest = args.precision == "highest"
    with jax.default_matmul_precision("highest") if highest else nullcontext():
        repeats = len(burn_times)
        if args.prebatch:
            # Audit the same prepared examples used by the timed fit. Drop
            # the original device arrays and gather indices before the run.
            batches, prep_ms = prebatch(inputs, batches, source)
            inputs = None
            emit(
                jax_batch_prep_ms=prep_ms,
                jax_prepared_bytes=sum(x.nbytes for x in batches),
            )
        runs = timed_fits(
            net,
            source,
            initial,
            inputs,
            batches,
            repeats,
            epsilon,
            rates,
            samples,
            combine=args.combine,
            policy_decay=args.policy_decay or 0.0,
            time_host=args.time_host,
            time_loss=args.time_loss,
            stepwise=args.stepwise,
        )
        fits = FitHistory(runs, window, export=bool(args.export_warm))
        times, warm = fits.times, fits.warm
        jax_flat, jax_losses = fits.flat, fits.losses
        emit(repeats=repeats)
        name = record_summary(data)
        report_times(name, burn_times, steps)
        report_times("jax", times, steps)
        emit(
            jax_warm_fits=len(warm),
            jax_warm_recent_mean=statistics.fmean(warm),
            jax_warm_recent_min=min(warm),
            jax_warm_recent_max=max(warm),
        )
        if inputs is None:
            report_objective(batches[2], None, jax_losses, window)
        else:
            report_objective(inputs[2], batches[0], jax_losses, window)
        if not objective_args or args.export_first:
            # Compare the first update at the recorded rate. Warmup and
            # decay only apply to the full refit.
            jax_first = audit_step(
                net, source, initial, inputs, batches, epsilon, args.combine
            )
            emit(first_step_rate=data["rate"])
        if args.export_gradient:
            from othello_fit import objective as batch_loss

            indices = tuple(x[0] for x in batches)

            def first_loss(weights, data, rows):
                return batch_loss(weights, data, rows, source, combine=args.combine)

            gradient = flatten_device(
                jax.jit(jax.grad(first_loss))(initial, inputs, indices)
            )
            finite(gradient, "first gradient")
            args.export_gradient.write_text(
                json.dumps(gradient.tolist(), allow_nan=False) + "\n"
            )
            emit(export_gradient=args.export_gradient)
        if not objective_args:
            report_losses(name, jax_losses, burn_losses, training)
            report_error("first_step_weights", jax_first, burn_first)
            report_error("final_weights", jax_flat, burn_flat)
        else:
            emit(
                **objective_args,
                loss_window=window,
                jax_first_loss=jax_losses[0],
                jax_last_loss=jax_losses[-1],
                jax_recent_loss=np.mean(jax_losses[-window:], dtype=np.float64),
            )
        # Compare repeats both to the exported fit and to the cold run
        # used as the reference by the Rust timer.
        cold = fits.first_spread
        emit(jax_repeat_weights_max_spread=fits.last_spread, jax_spread_from_first=cold)
        report_holdout(net, {name: burn_final, "jax": fits.params}, test)
        if args.profile:
            profile_dispatch(
                net,
                source,
                initial,
                inputs,
                batches,
                repeats,
                epsilon,
                (jax_flat, jax_losses),
                rates,
                samples,
                combine=args.combine,
                policy_decay=args.policy_decay or 0.0,
            )

    if args.export_warm:
        write_warm(args.export_warm, (flat.tolist() for flat in fits.exports))
        for index, (elapsed, recent) in enumerate(zip(times[1:], warm, strict=True), 1):
            emit(
                jax_warm_index=index, jax_fit_ms=elapsed, jax_recent_window_loss=recent
            )
        emit(export_warm=args.export_warm)
    if args.export_first:
        args.export_first.write_text(
            json.dumps(jax_first.tolist(), allow_nan=False) + "\n"
        )
        emit(export_first=args.export_first)
    if args.export:
        args.export.write_text(json.dumps(jax_flat.tolist(), allow_nan=False) + "\n")
        emit(export=args.export)

    # Keep device arrays and full models out of the returned timing report.
    return {
        "times": list(map(float, times)),
        "spread": float(cold),
        "first_loss": float(jax_losses[0]),
        **(
            {"curve": jax_losses.tolist()} if getattr(args, "loss_curve", False) else {}
        ),
        "recent_loss": statistics.fmean(warm),
    }
