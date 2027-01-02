"""Shared validation of the one Rust export sent to both workers."""

import hashlib
import json

import numpy as np

SHAPES = {"tiny": [1, 12, 7, 3], "odd": [17, 12, 31, 3], "wide": [128, 32, 128, 8]}
OBJECTIVES = ("ce", "soft", "mse", "joint")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def class_width(objective, outputs):
    """Class logits occupy the prefix. Regression uses all remaining columns."""
    if objective == "mse":
        return 0
    return (outputs + 1) // 2 if objective == "joint" else outputs


def check_recording(objective, gradient, width):
    check(
        objective != "joint" or (gradient is False and width is None),
        "joint excludes --gradient and --rolling",
    )


def array(values, shape, name):
    raw = np.asarray(values)
    check(raw.dtype.kind in "iuf" and raw.shape == shape, f"expected {name} {shape}")
    with np.errstate(over="ignore"):
        a = raw.astype("<f4", copy=False)
    check(np.isfinite(a).all(), f"nonfinite f32 {name}")
    return a


def group_rows(x, y, schedule, steps):
    """Batch zero and Adam time one belong to the unmeasured prefix."""
    order = np.arange(1, steps) % len(x)
    rows = (x[order], y[order])
    return rows if schedule is None else (*rows, schedule[1:steps])


def fixture(data):
    spec = data["spec"]
    check("group" not in spec or spec["group"] is True, "invalid group flag")
    shape, seed = spec["shape"], spec["seed"]
    check(
        shape in SHAPES.values() and all(type(n) is int for n in shape), "unknown shape"
    )
    check(type(seed) is int and 0 <= seed < 2**64, "invalid seed")
    objective = spec["objective"]
    check(
        objective in OBJECTIVES and spec["rate"] == 0.004, "invalid objective or rate"
    )
    check_recording(
        objective, data.get("gradient_graph", False), data.get("rolling_width")
    )
    b, d, h, c = shape
    size = (d + 1) * h + (h + 1) * c
    tx, ty = zip(*data["train"], strict=True)
    arrays = (
        array(data["weights"], (size,), "weights"),
        array(tx, (16 * b, d), "features"),
        array(ty, (16 * b, c), "labels"),
        array(data["eval_x"], (512, d), "holdout features"),
        array(data["eval_y"], (512, c), "holdout labels"),
    )
    _, x, y, ex, ey = arrays
    classes = class_width(objective, c)
    if classes:
        other = 0.0 if objective == "ce" else 1.0
        for labels in (y, ey):
            target = labels[:, :classes]
            check(
                np.all((target == 7).sum(axis=1) == 1)
                and np.all((target == 7) | (target == other)),
                "invalid class counts",
            )
    check(set(map(bytes, x)).isdisjoint(map(bytes, ex)), "train/test overlap")
    # Both completion boundaries use the same data identity.
    workload = {k: v for k, v in spec.items() if k != "group"}
    hasher = hashlib.sha256(
        json.dumps(workload, sort_keys=True, allow_nan=False).encode()
    )
    for a in arrays:
        hasher.update(a.tobytes())
    return hasher.hexdigest(), arrays
