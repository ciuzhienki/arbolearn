"""Validate the recorded row order before any indexed NumPy or JAX gather."""

from collections import Counter

import burn_net
import numpy as np

BATCH = 32


def batch_indices(values, size, name):
    """Check the range here, since JAX clamps invalid indices without an error."""
    rows = np.asarray(values)
    if (
        rows.ndim != 2
        or rows.shape[0] < 1
        or rows.shape[1] != BATCH
        or not np.issubdtype(rows.dtype, np.integer)
        or burn_net._contains_bool(values, 2)
    ):
        raise ValueError(f"{name} must be an integer matrix [T, {BATCH}]")
    highest = int(rows.max())
    if rows.min() < 0 or highest >= size:
        raise ValueError(f"{name} has indices outside 0..{size - 1}")
    if highest > np.iinfo(np.int32).max:
        raise ValueError(f"{name} has indices outside int32")
    return rows.astype(np.int32, copy=False)


def check_passes(rows, size, name):
    """Every pass over the pool must visit each row once before any row repeats."""
    flat = rows.ravel()
    for start in range(0, len(flat), size):
        used = flat[start : start + size]
        if len(np.unique(used)) != len(used):
            raise ValueError(f"{name} repeats a row in pass {start // size}")


def count_epochs(steps, split):
    """Rust drops only the last partial batch after a whole number of epochs."""
    epochs = -(-steps * BATCH // split)
    if epochs * split // BATCH != steps:
        raise ValueError(f"{steps} batches do not cover whole epochs of {split} rows")
    return epochs


def check_rounds(rows, widths):
    """Within a pass each active parent supplies one child per round."""
    parents = np.repeat(np.arange(len(widths)), widths)
    flat = rows.ravel()
    for start in range(0, len(flat), len(parents)):
        rest = parents[flat[start : start + len(parents)]]
        pending = np.array(widths)
        while len(rest):
            active = np.count_nonzero(pending)
            group, rest = rest[:active], rest[active:]
            if np.any(pending[group] == 0) or len(np.unique(group)) != len(group):
                raise ValueError("value batch violates child rounds")
            pending[group] -= 1


def check_siblings(rows, positions):
    """Recover all permissible sibling pairs from the solved action scores."""
    slots = []
    pairs = Counter()
    single = Counter()
    for parent, position in enumerate(positions):
        scores = [score for _, score in position["values"]]
        slots.extend((parent, x) for x in scores)
        scores.sort()
        half = len(scores) // 2
        for lo, hi in zip(scores[:half], reversed(scores), strict=False):
            pairs[parent, lo, hi] += 1
        if len(scores) % 2:
            single[parent, scores[half]] += 1

    flat = rows.ravel()
    for start in range(0, len(flat), len(slots)):
        remain, spare = pairs.copy(), single.copy()
        segment = flat[start : start + len(slots)]
        for i in range(0, len(segment) - 1, 2):
            left, right = (slots[j] for j in segment[i : i + 2])
            (a, x), (b, y) = left, right
            if a == b:
                remain[a, min(x, y), max(x, y)] -= 1
            else:
                spare[left] -= 1
                spare[right] -= 1
        if len(segment) % 2:
            parent, score = slots[segment[-1]]
            if len(segment) == len(slots):
                spare[parent, score] -= 1
            else:
                # A truncated pair must have a possible partner. The only
                # remaining unpaired middle child must come last in a pass.
                paired = any(
                    n > 0 and p == parent and score in (lo, hi)
                    for (p, lo, hi), n in remain.items()
                )
                if not paired and (spare[parent, score] < 1 or spare.total() < 2):
                    raise ValueError("value batch violates sibling pairing")
        if any(x < 0 for x in (*remain.values(), *spare.values())):
            raise ValueError("value batch violates sibling pairing")


def check_strata(rows, labels):
    """Allocate each packet one draw at a time, including a pass boundary."""
    values = np.asarray(labels)
    if (
        values.ndim != 1
        or not values.size
        or burn_net._contains_bool(labels, 1)
        or not np.isin(values, (-1, 0, 1)).all()
    ):
        raise ValueError("expected solved mover labels")
    group = values.astype(np.int64) + 1
    targets = np.bincount(group, minlength=3) / len(group)
    used = np.zeros(3, dtype=np.int64)
    for batch in rows:
        rest = batch
        while len(rest):
            start = int(used.sum())
            count = min(len(rest), len(group) - start)
            packet, rest = rest[:count], rest[count:]
            deficit = targets * (start + count) - used
            expected = np.zeros(3, dtype=np.int64)
            for _ in range(count):
                expected[np.argmax(deficit - expected)] += 1
            if not np.array_equal(np.bincount(group[packet], minlength=3), expected):
                raise ValueError("value batch violates stratified allocation")
            used += expected
            if start + count == len(group):
                used.fill(0)


def check_batches(data, split, examples):
    policy_rows = batch_indices(data["policy_batches"], split, "policy_batches")
    value_rows = batch_indices(data["value_batches"], examples, "value_batches")
    if policy_rows.shape != value_rows.shape:
        raise ValueError("policy and value batches have different lengths")
    if data["source"] in ("roots", "separate") and not np.array_equal(
        policy_rows, value_rows
    ):
        raise ValueError("root targets require the same row indices")
    check_passes(policy_rows, split, "policy_batches")
    check_passes(value_rows, examples, "value_batches")
    if data.get("value_order") == "rounds":
        check_rounds(value_rows, [len(p["values"]) for p in data["positions"][:split]])
    if data.get("value_order") == "siblings":
        check_siblings(value_rows, data["positions"][:split])
    if data.get("value_order") == "stratified":
        check_strata(value_rows, data["value_labels"])
    count_epochs(len(policy_rows), split)
    return policy_rows, value_rows
