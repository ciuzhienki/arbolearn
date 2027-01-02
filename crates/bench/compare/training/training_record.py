"""Read a Burn Othello training record and check the parts that need no reference backend."""

import json
import math
import statistics
from itertools import pairwise

import burn_net
import numpy as np
from training_batches import (
    BATCH,
    batch_indices,
    check_batches,
    check_passes,
    check_rounds,
    check_siblings,
    check_strata,
    count_epochs,
)
from training_views import AUGMENTATIONS, orientations

__all__ = [
    "BATCH",
    "FEATURES",
    "KEYS",
    "PLANE_SHAPE",
    "batch_indices",
    "canonical_keys",
    "check_batches",
    "check_child_split",
    "check_features",
    "check_passes",
    "check_positions",
    "check_rounds",
    "check_siblings",
    "check_split",
    "check_strata",
    "check_value_split",
    "count_epochs",
    "emit",
    "finite",
    "flatten",
    "load",
    "load_weights",
    "policy_target",
    "record_summary",
    "report_choices",
    "report_data",
    "report_error",
    "report_times",
    "require_array",
    "require_equal",
    "training_count",
    "training_views",
]

PLANE_SHAPE = (burn_net.BOARD, burn_net.BOARD, burn_net.PLANES)
FEATURES = math.prod(PLANE_SHAPE)
KEYS = [
    "width",
    "blocks",
    "weights",
    "first",
    "final",
    "losses",
    "ms",
    "source",
    "positions",
    "holdout",
    "features",
    "value_features",
    "value_labels",
    "policy_batches",
    "value_batches",
    "epsilon",
    "rate",
]


def emit(**fields):
    for key, value in fields.items():
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(value):
                raise ValueError(f"non-finite {key}")
            value = f"{value:.8g}"
        print(f"{key}={value}", flush=True)


def finite(values, name):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite {name}")
    return values


def load(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError("expected a JSON object")
    missing = [key for key in KEYS if key not in data]
    if missing:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    if data["rate"] != 0.001 or data["epsilon"] != 1e-5:
        raise ValueError("expected the recorded learning rate and Adam epsilon")
    if data["source"] not in ("roots", "children", "tree", "separate"):
        raise ValueError("source must be roots, children, tree, or separate")
    if data["source"] != "tree" and (data["source"] == "separate") != (
        "value_positions" in data
    ):
        raise ValueError("inconsistent separate value positions")
    if "augmentation" in data and data["augmentation"] not in AUGMENTATIONS:
        raise ValueError("unknown training augmentation")
    if "value_order" in data and (
        data["source"] != "children"
        or data["value_order"] not in ("rounds", "stratified", "siblings")
    ):
        raise ValueError("invalid recorded value order")
    for name in ("init_seed", "shuffle_seed"):
        if name in data:
            seed = data[name]
            if type(seed) is not int or not 0 <= seed < 2**64:
                raise ValueError(f"{name} must be an unsigned 64-bit integer")
    trainer = data.setdefault("trainer", "Burn")
    if trainer not in ("Burn", "Winograd", "cuDNN"):
        raise ValueError("invalid trainer")
    preparation = data.setdefault("preparation_ms", 0.0)
    if type(preparation) not in (int, float) or not (0 <= preparation < math.inf):
        raise ValueError("invalid preparation time")
    mode = data.get("math")
    if mode is not None and (
        trainer != "cuDNN"
        or mode
        not in (
            "fma",
            "tf32",
            "fma-auto",
            "tf32-auto",
            "winograd",
            "winograd-rows",
            "winograd-tiles",
            "fma-board",
        )
    ):
        raise ValueError("invalid convolution math mode")
    kernel = data.get("filter_gradient")
    if kernel is not None and (
        trainer != "cuDNN"
        or kernel not in ("cuDNN", "tiled", "rows")
        or (kernel == "rows") != (mode in ("winograd-rows", "winograd-tiles"))
        or (kernel == "tiled" and mode not in ("fma", "fma-board"))
        or (mode == "fma-board" and kernel != "tiled")
    ):
        raise ValueError("invalid filter gradient")
    spread = data.get("repeat_weights_max_spread")
    if spread is not None and (
        type(spread) not in (int, float) or not (0 <= spread < math.inf)
    ):
        raise ValueError("invalid weight spread")
    return data


def record_summary(data):
    """Label timings with the actual trainer, including the one-time preparation cost."""
    emit(trainer=data["trainer"], preparation_ms=data["preparation_ms"])
    if "augmentation" in data:
        emit(augmentation=data["augmentation"])
    if data["trainer"] == "cuDNN":
        emit(math=data.get("math") or "unspecified")
        if data.get("filter_gradient"):
            emit(filter_gradient=data["filter_gradient"])
    if data.get("repeat_weights_max_spread") is not None:
        emit(repeat_weights_max_spread=data["repeat_weights_max_spread"])
    return data["trainer"].lower()


def check_positions(positions, *, distinct=True):
    """Reject entries that the padding and filler values of the dataset would hide."""

    def is_move(move):
        return burn_net._is_int(move) and 0 <= move < burn_net.SLOTS

    if not isinstance(positions, list) or not positions:
        raise ValueError("invalid positions")
    for i, position in enumerate(positions):
        if not isinstance(position, dict) or not isinstance(
            position.get("moves"), list
        ):
            raise TypeError(f"invalid history in position {i}")
        pairs = position.get("values")
        if (
            not isinstance(pairs, list)
            or len(pairs) < 2
            or any(
                not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in pairs
            )
        ):
            raise ValueError(f"wrong legal moves at position {i}")
        actions, scores = zip(*pairs, strict=True)
        if not all(map(is_move, position["moves"])) or not all(map(is_move, actions)):
            raise ValueError(f"invalid move in position {i}")
        if any(a >= b for a, b in pairwise(actions)):
            raise ValueError(
                f"actions must be unique and in slot order at position {i}"
            )
        # NaN fails the range check too.
        if not all(type(s) is int and -1 <= s <= 1 for s in scores):
            raise ValueError(f"invalid score in position {i}")
        # Both training and held-out policy roots are decisions with a
        # choice of outcomes. An independent value root can be a forced loss.
        if distinct and len(set(scores)) < 2:
            raise ValueError(f"position {i} has no distinct outcomes")


def require_equal(rust, expected, name, source="Pgx"):
    if rust.shape != expected.shape:
        raise ValueError(
            f"{name}: Rust shape {rust.shape}, {source} shape {expected.shape}"
        )
    wrong = np.argwhere(rust != expected)
    if len(wrong):
        at = tuple(wrong[0].tolist())
        raise ValueError(
            f"{name}: {len(wrong)} differences from {source}, first at {at}, "
            f"Rust {rust[at]}, {source} {expected[at]}"
        )


def require_array(array, shape, dtype, name):
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(
            f"{name}: got {array.dtype}{array.shape}, expected {dtype}{shape}"
        )


def check_features(values, observation, name, source="Pgx"):
    count = len(observation)
    require_array(observation, (count, *PLANE_SHAPE), "bool", f"{source} {name}")
    rust = burn_net._float32_array(values, (count, FEATURES), name)
    expected = np.asarray(observation, np.float32).reshape(count, FEATURES)
    require_equal(rust, expected, name, source)
    return rust


def canonical_keys(planes):
    """Identify mover-relative positions up to rotations and reflections."""
    boards = np.asarray(planes, dtype=bool).reshape(-1, *PLANE_SHAPE)
    orbit = [
        np.rot90(batch, k, axes=(1, 2))
        for batch in (boards, boards[:, :, ::-1])
        for k in range(4)
    ]
    return [
        min(board.tobytes() for board in group) for group in zip(*orbit, strict=True)
    ]


def check_split(features, split):
    """Require distinct decision roots, including within either partition."""
    keys = canonical_keys(features)
    train, test = set(keys[:split]), set(keys[split:])
    if len(train) != split or len(test) != len(keys) - split:
        raise ValueError("duplicate observations in a split")
    if train & test:
        raise ValueError(f"{len(train & test)} positions are in both splits")


def training_count(data):
    """Check the positions and return how many precede the holdout."""
    check_positions(data["positions"])
    holdout = burn_net._checked_int(data["holdout"], 1, "holdout")
    split = len(data["positions"]) - holdout
    if split < 1:
        raise ValueError("holdout leaves no training positions")
    if "value_positions" in data:
        check_positions(data["value_positions"], distinct=False)
        if len(data["value_positions"]) != split:
            raise ValueError("need one value position per policy training row")
    return split


def check_child_split(roots, children, split, widths):
    """Reject any root or child crossing the split. Allow in-split transpositions."""
    keys = canonical_keys(roots)
    child_keys = canonical_keys(children)
    if len(widths) != len(keys) or sum(widths) != len(child_keys):
        raise ValueError("child counts do not match the positions")
    boundary = sum(widths[:split])
    used = set(keys[:split]) | set(child_keys[:boundary])
    start = boundary
    for i in range(split, len(keys)):
        end = start + widths[i]
        if keys[i] in used or not used.isdisjoint(child_keys[start:end]):
            raise ValueError(f"position {i} overlaps the training positions")
        start = end
    return boundary


def check_value_split(values, roots, children):
    """Exclude policy and evaluation roots and children under all board symmetries."""
    training = set(canonical_keys(values))
    if len(training) != len(values):
        raise ValueError("duplicate or symmetric value positions")
    if not training.isdisjoint(canonical_keys(roots)) or not training.isdisjoint(
        canonical_keys(children)
    ):
        raise ValueError("value roots overlap policy or evaluation roots or children")


def policy_target(scores, legal, *, epsilon=None, temperature=None, optimality=None):
    """Independent reference for greedy, epsilon-greedy and Boltzmann targets."""
    scores, legal = np.asarray(scores, np.float64), np.asarray(legal)
    if (
        scores.ndim == 0
        or not scores.size
        or legal.shape != scores.shape
        or legal.dtype != bool
    ):
        raise ValueError("expected matching scores and legal masks")
    if not legal.any(-1).all() or not np.isfinite(scores[legal]).all():
        raise ValueError("expected finite legal scores in every row")
    scores = np.where(legal, scores, -np.inf)
    best = scores.max(-1, keepdims=True)
    if optimality is not None:
        if temperature is None or not 0 <= optimality <= 1:
            raise ValueError("optimality needs a fraction and a temperature")
        # Preserve the mask even at alpha=1. Tied optima share the hit bonus.
        payoff = np.where(legal, scores, 0.0)
        hit = np.where(scores == best, 1.0, -1.0)
        scores = np.where(legal, payoff + optimality * (hit - payoff), -np.inf)
        best = scores.max(-1, keepdims=True)
    if temperature is not None:
        if epsilon is not None or not 0 < temperature < math.inf:
            raise ValueError("expected a single positive finite temperature")
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp((scores - best) / temperature)
        return weights / weights.sum(-1, keepdims=True)
    mask = scores == best
    policy = mask / mask.sum(-1, keepdims=True)
    if epsilon is None:
        return policy
    if not 0 <= epsilon <= 1:
        raise ValueError("invalid exploration probability")
    return (1 - epsilon) * policy + epsilon * legal / legal.sum(-1, keepdims=True)


def training_views(data, inputs, batches):
    """Reconstruct the recorded training views after validating the original rows."""
    if "augmentation" not in data:
        return inputs, batches
    if data["augmentation"] not in AUGMENTATIONS:
        raise ValueError("unknown training augmentation")
    # Build output-to-input maps independently of the Rust bitboard code.
    order = []
    for code in range(8):
        x = np.arange(64).reshape(8, 8)
        if code & 1:
            x = x.T
        if code & 2:
            x = x[:, ::-1]
        if code & 4:
            x = x[::-1]
        order.append(np.append(x, 64))  # pass
    policy, value = batches
    if policy.ndim != 2 or policy.shape != value.shape:
        raise ValueError("expected matching policy and value batches")

    def maps(rows):
        return np.asarray(order)[orientations(data["augmentation"], rows)]

    p, v = policy.reshape(-1, 1), value.reshape(-1, 1)
    indices = maps(policy)

    def boards(x, rows, mapping):
        flat = np.asarray(x).reshape(len(x), 64, -1)
        return flat[rows, mapping[:, :-1]].reshape(-1, *PLANE_SHAPE)

    obs, legal, target, next_obs, result = inputs
    views = (
        boards(obs, p, indices),
        np.asarray(legal)[p, indices],
        np.asarray(target)[p, indices],
        boards(next_obs, v, maps(value)),
        np.asarray(result)[v.ravel()],
    )
    ids = np.arange(policy.size, dtype=policy.dtype).reshape(policy.shape)
    return views, (ids, ids)


def report_data(data, split, examples, batches):
    policy_rows, value_rows = batches
    emit(
        source=data["source"],
        train=split,
        holdout=len(data["positions"]) - split,
        value_examples=examples,
        steps=len(policy_rows),
        same_batch_rows=np.array_equal(policy_rows, value_rows),
        data_match=True,
    )


def flatten(params):
    """Invert burn_net.host_parameters, with kernels ordered output, input, row, column."""
    stem, blocks, policy, value = params
    kernels = [stem, *(kernel for pair in blocks for kernel in pair)]
    parts = [kernel.transpose(3, 2, 0, 1) for kernel in kernels] + [policy, value]
    flat = np.concatenate([part.ravel() for part in parts])
    if flat.dtype != np.float32:
        raise ValueError(f"weights have dtype {flat.dtype}")
    return finite(flat, "weights")


def load_weights(data, key, parameters=burn_net.host_parameters, flatten=flatten):
    """Return the parameters and the flat vector after a layout round trip."""
    params = parameters({**data, "weights": data[key]})
    flat = flatten(params)
    expected = np.asarray(data[key], np.float32).ravel()
    if not np.array_equal(flat.view(np.uint32), expected.view(np.uint32)):
        raise ValueError(f"layout round trip changed {key}")
    return params, flat


def report_times(name, times, steps):
    cold, warm = times[0], statistics.median(times[1:])
    emit(
        **{
            f"{name}_cold_ms": cold,
            f"{name}_warm_median_ms": warm,
            f"{name}_cold_ms_per_step": cold / steps,
            f"{name}_warm_median_ms_per_step": warm / steps,
        }
    )


def report_error(name, observed, expected):
    delta = np.abs(observed.astype(np.float64) - expected)
    emit(**{f"{name}_max_abs_error": delta.max()})
    emit(**{f"{name}_mean_abs_error": delta.mean()})


def report_choices(name, moves, scores, legal):
    """Grade one holdout move per position by its solved score."""
    rows = np.arange(len(scores))
    selected = np.asarray(moves)
    if (
        selected.shape != rows.shape
        or not np.issubdtype(selected.dtype, np.integer)
        or burn_net._contains_bool(moves, 1)
        or np.any(selected < 0)
        or np.any(selected >= legal.shape[1])
        or not legal[rows, selected].all()
    ):
        raise ValueError(f"{name} chose an illegal holdout move")
    regret = np.where(legal, scores, -np.inf).max(-1) - scores[rows, selected]
    hits = regret == 0
    emit(
        **{
            f"{name}_holdout_optimal": int(hits.sum()),
            f"{name}_holdout_optimal_rate": hits.mean(),
            f"{name}_holdout_mean_regret": regret.mean(),
        }
    )
