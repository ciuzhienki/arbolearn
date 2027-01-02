"""Small, structured witnesses for numerical checks on control worker output."""

import math

import numpy as np
from control_metrics import ATOL, RTOL


class NumericalMismatch(AssertionError):
    def __init__(self, cause, detail):
        super().__init__(str(cause))
        self.detail = detail


class InvalidValue(ValueError):
    def __init__(self, message, operation, field, **detail):
        super().__init__(message)
        self.detail = {
            "kind": "invalid_value",
            "operation": operation,
            "field": field,
            **detail,
        }


def number(value):
    """Never echo worker text. Keep even non-finite values valid JSON."""
    if not isinstance(value, (float, int, np.floating, np.integer)):
        return None
    try:
        x = float(value)
    except OverflowError:
        return None
    return x if math.isfinite(x) else str(x)


def position(field, index):
    # Array indices are zero-based. Loss k precedes update k, numbered from 1.
    return {"index": index, **({"step": index + 1} if field == "losses" else {})}


def first_difference(actual, reference, field):
    a, b = np.asarray(actual), np.asarray(reference)
    if a.shape != b.shape:
        return None
    different = ~np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
    if not different.any():
        return None
    i = int(different.argmax())
    x, y = float(a.flat[i]), float(b.flat[i])
    return {
        **position(field, i),
        "actual": number(x),
        "reference": number(y),
        "abs_difference": number(abs(x - y)),
        "tolerance": number(ATOL + RTOL * abs(y)),
    }


def assert_close(
    actual,
    reference,
    operation,
    field,
    *,
    comparison="peer",
    worker=None,
    losses=None,
    pair_index=None,
):
    """Let NumPy decide the check, then locate evidence only on failure."""
    message = (
        "unstable predictions or losses on identical replay"
        if comparison != "peer"
        else ""
    )
    try:
        np.testing.assert_allclose(
            actual, reference, rtol=RTOL, atol=ATOL, err_msg=message
        )
    except AssertionError as cause:
        detail = {
            "kind": "numerical_mismatch",
            "operation": operation,
            "field": field,
            "comparison": comparison,
            "worker": "rust" if comparison == "peer" else worker,
            "rtol": RTOL,
            "atol": ATOL,
            **(first_difference(actual, reference, field) or {}),
        }
        # Q is checked first. A final prediction can mask much earlier drift.
        if losses is not None:
            detail["first_loss_mismatch"] = first_difference(*losses, "losses")
        if pair_index is not None:
            detail["pair_index"] = pair_index
        raise NumericalMismatch(cause, detail) from None


def finite_column(values, operation, field, worker, message):
    try:
        valid = np.isfinite(values)
    except TypeError:
        # A non-finite Rust float can arrive as JSON null.
        valid = np.array(
            [isinstance(number(x), float) for x in np.asarray(values).flat]
        )
        if valid.all():
            raise  # Do not accept a dtype rejected by the original finite check.
    if not valid.all():
        i = int(valid.argmin())
        raise InvalidValue(
            message,
            operation,
            field,
            worker=worker,
            actual=number(np.asarray(values).flat[i]),
            **position(field, i),
        )


def validate_quality(quality, operation, worker):
    fields = ("start", "mean", "q_rmse")
    if set(quality) != set(fields):
        raise ValueError("invalid exact policy score")
    for field in fields:
        value = number(quality[field])
        if not isinstance(value, float):
            raise InvalidValue(
                "non-finite exact policy score",
                operation,
                field,
                worker=worker,
                actual=value,
            )


def stable_quality(samples, operation, worker):
    for field in ("mean", "start"):
        reference = samples[0]["quality"][field]
        for i, row in enumerate(samples):
            value = row["quality"][field]
            if value != reference:
                raise InvalidValue(
                    f"unstable {worker} policy return across fresh workers",
                    operation,
                    field,
                    comparison="across_workers",
                    worker=worker,
                    pair_index=i,
                    actual=number(value),
                    reference=number(reference),
                )
