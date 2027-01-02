"""Check a recorded Burn fit with NumPy, without JAX, Pgx, or a second optimizer."""

import burn_net
import numpy as np
from burn_search import numpy_roots
from panel_check import captures, replay_board
from training_record import (
    PLANE_SHAPE,
    check_batches,
    check_child_split,
    check_features,
    check_split,
    check_value_split,
    count_epochs,
    emit,
    load,
    load_weights,
    policy_target,
    record_summary,
    report_choices,
    report_data,
    report_times,
    require_equal,
    training_count,
    training_views,
)

CHUNK = 256
# Reduced-precision products on a GPU can move a logit by almost 1e-3.
LOSS_TOLERANCE = 2e-3
WEIGHT_TOLERANCE = 1e-6


def observe(board, player):
    """Return the two planes relative to the mover."""
    cells = np.asarray(board) * player
    return np.stack([cells == 1, cells == -1], -1).reshape(PLANE_SHAPE)


def replay_roots(positions):
    roots = []
    for i, position in enumerate(positions):
        try:
            roots.append(observe(*replay_board(position["moves"])))
        except ValueError as error:
            raise ValueError(f"position {i}: {error}") from error
    return np.stack(roots)


def grade(positions, features, params, *, distinct=True):
    """Check the legal moves and return the solved scores and network priors by slot."""
    scores, priors = [], []
    for start in range(0, len(positions), CHUNK):
        rows = [
            {**position, "features": planes}
            for position, planes in zip(
                positions[start : start + CHUNK],
                features[start : start + CHUNK],
                strict=True,
            )
        ]
        try:
            solved, prior, _ = numpy_roots(rows, params)
        except ValueError as error:
            raise ValueError(f"in the block from position {start}: {error}") from error
        scores.append(solved)
        priors.append(prior)
    scores, priors = np.concatenate(scores), np.concatenate(priors)
    worst = np.where(scores > -2, scores, 2).min(-1)
    tied = np.flatnonzero(worst == scores.max(-1))
    if distinct and len(tied):
        raise ValueError(f"position {tied[0]} has no distinct outcomes")
    return scores, priors


def replay_children(positions, planes, split):
    """Generate every legal successor from the checked board, in slot order."""
    children, widths = [], []
    for i, (position, root) in enumerate(zip(positions, planes, strict=True)):
        board = (root[..., 0].astype(np.int8) - root[..., 1]).ravel().tolist()
        legal = []
        for action in range(64):
            flips = captures(board, action, 1)
            if flips:
                legal.append(action)
                child = board.copy()
                child[action] = 1
                for square in flips:
                    child[square] = 1
                children.append(observe(child, -1))
        if len(legal) < 2 or legal != [a for a, _ in position["values"]]:
            raise ValueError(f"wrong legal moves at position {i}")
        widths.append(len(legal))
    children = np.stack(children)
    boundary = check_child_split(planes, children, split, widths)
    return children, boundary


def prepare(data, final):
    """Rebuild every array from the move histories and require agreement with Rust."""
    split = training_count(data)
    positions = data["positions"]
    planes = replay_roots(positions)
    features = check_features(data["features"], planes, "features", "NumPy")
    check_split(features, split)
    scores, priors = grade(positions, features, final)
    legal = scores > -2

    children, boundary = replay_children(positions, planes, split)
    if "value_positions" in data:
        extra = data["value_positions"]
        value_planes = replay_roots(extra)
        check_value_split(value_planes, planes, children)
        outcomes, _ = grade(
            extra, value_planes.reshape(split, -1), final, distinct=False
        )
        values = outcomes.max(-1)
    elif data["source"] == "children":
        value_planes = children[:boundary]
        # Solved scores belong to the parent. The other player moves next.
        values = -scores[:split][legal[:split]]
    else:
        value_planes, values = planes[:split], scores[:split].max(-1)
    if data["source"] == "tree":
        value_planes = np.concatenate((value_planes, children[:boundary]))
        values = np.concatenate((values, -scores[:split][legal[:split]]))
    check_features(data["value_features"], value_planes, "value_features", "NumPy")
    labels = burn_net._float32_array(
        data["value_labels"], (len(values),), "value_labels"
    )
    require_equal(labels, values.astype(np.float32), "value_labels", "NumPy")

    batches = check_batches(data, split, len(values))
    epochs = count_epochs(len(batches[0]), split)
    report_data(data, split, len(values), batches)
    emit(epochs=epochs)
    target = policy_target(scores[:split], legal[:split])
    inputs = planes[:split], legal[:split], target, value_planes, values
    inputs, batches = training_views(data, inputs, batches)
    return inputs, batches, (priors[split:], scores[split:], legal[split:])


def batch_loss(params, inputs, policy_rows, value_rows):
    """Compute the training loss in double precision, without a gradient."""
    planes, legal, target = (x[policy_rows] for x in inputs[:3])
    value_planes, values = (x[value_rows] for x in inputs[3:])
    logits = burn_net.reference(params, planes.astype(np.float32))[:, :-1]
    logits = np.where(legal, logits, -np.inf)
    scale = np.logaddexp.reduce(logits, axis=1, keepdims=True)
    log_p = np.where(legal, logits - scale, 0)
    estimates = burn_net.reference(params, value_planes.astype(np.float32))[:, -1]
    return (-(target * log_p).sum(-1) + (estimates - values) ** 2).mean()


def check_losses(name, losses, models, inputs, batches):
    """Recompute each loss whose weights are in the record. Rust reports it before the update."""
    for step, (params, rows) in enumerate(
        zip(models, zip(*batches, strict=True), strict=False)
    ):
        expected = batch_loss(params, inputs, *rows)
        error = abs(float(losses[step]) - expected)
        emit(
            **{
                f"{name}_loss_{step}": losses[step],
                f"numpy_loss_{step}": expected,
                f"loss_{step}_abs_error": error,
            }
        )
        if error > LOSS_TOLERANCE:
            raise ValueError(f"loss {step} does not match the recorded weights")
    emit(
        losses_recomputed=min(len(models), len(losses)),
        **{f"{name}_last_loss": losses[-1]},
    )


def check_updates(initial, first, final, rate):
    """Bias correction limits the first Adam update of every weight to the learning rate."""
    start = initial.astype(np.float64)
    step, total = np.abs(first - start).max(), np.abs(final - start).max()
    emit(first_step_max_change=step, final_max_change=total)
    # Stationary points, including all-zero initializations, can have no updates.
    emit(first_step_unchanged=step == 0, final_unchanged=total == 0)
    if step > rate + WEIGHT_TOLERANCE:
        raise ValueError(f"the first step moved a weight by {step:.8g}")


def run(args):
    data = load(args.file)
    emit(
        numpy=np.__version__,
        device="numpy",
        width=data["width"],
        blocks=data["blocks"],
        optimizer_replayed=False,
    )
    times = burn_net._validate_times(data["ms"])
    initial, initial_flat = load_weights(data, "weights")
    first, first_flat = load_weights(data, "first")
    final, final_flat = load_weights(data, "final")
    inputs, batches, (priors, scores, legal) = prepare(data, final)
    steps = len(batches[0])
    losses = burn_net._float32_array(data["losses"], (steps,), "losses")

    emit(repeats=len(times))
    name = record_summary(data)
    report_times(name, times, steps)
    check_losses(name, losses, (initial, first), inputs, batches)
    check_updates(initial_flat, first_flat, final_flat, data["rate"])
    report_choices(name, priors.argmax(-1), scores, legal)
    emit(record_valid=True)
