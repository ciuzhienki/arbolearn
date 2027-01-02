"""Compare repeated losses and dense predictions outside the worker timers."""

import numpy as np
from _fixture import array, check, class_width
from control_failure import first_difference
from control_metrics import ATOL, RTOL

WORKERS = ("rust", "jax")


def score(z, labels, objective):
    """Evaluate both dense heads in f64 after timing."""
    z, y = z.astype(np.float64), labels.astype(np.float64)
    classes = class_width(objective, z.shape[1])
    quality = {}
    if classes:
        logits, counts = z[:, :classes], y[:, :classes]
        shifts = logits - logits.max(axis=1, keepdims=True)
        lp = shifts - np.log(np.exp(shifts).sum(axis=1, keepdims=True))
        normalized = counts / counts.sum(axis=1, keepdims=True)
        quality["ce"] = float(np.mean(-(lp * normalized).sum(axis=1)))
        quality["accuracy"] = float(np.mean(logits.argmax(1) == counts.argmax(1)))
    if classes < z.shape[1]:
        err = z[:, classes:] - y[:, classes:]
        quality["rmse"] = float(np.sqrt(np.mean(err**2)))
        quality["mae"] = float(np.mean(abs(err)))
    return quality


def initial_loss(spec, arrays):
    # Independent host check of both projections and the reduction axes.
    b, d, h, c = spec["shape"]
    original, x, y, _, _ = arrays
    w, bias, v, offset = np.split(original.astype(np.float64), [d * h, (d + 1) * h, -c])
    z = np.maximum(x[:b] @ w.reshape(d, h) + bias, 0) @ v.reshape(h, c) + offset
    objective = spec["objective"]
    scores = score(z, y[:b], objective)
    return scores.get("ce", 0.0) + scores.get("rmse", 0.0) ** 2


def compare(a, b, field):
    diff = first_difference(a, b, field)
    if diff and field == "losses":
        repeat, step = divmod(diff["index"], a.shape[1])
        diff.update(repeat=repeat, step=step + 1)
    delta = np.abs(a.astype(np.float64) - b)
    return {"max_abs": float(delta.max(initial=0.0)), "first": diff}


def verify(
    records, original, labels, objective, steps, count, reference, *, keys=WORKERS
):
    candidate, baseline = keys
    check(candidate != baseline and set(keys) == records.keys(), "wrong worker pair")
    fields, report = {}, {}
    for key in keys:
        record = records[key]
        losses = array(record["traces"], (count, steps), f"{key} losses")
        check(np.all(losses >= 0), "negative loss")
        params = array(record["params"], original.shape, f"{key} params")
        preds = array(record["scores"], labels.shape, f"{key} scores")
        if steps == 0 and not np.array_equal(original, params):
            i = int(np.argmax(original != params))
            raise ValueError(
                f"{key} parameter {i} starts at {float(params[i])}, expected {float(original[i])}"
            )
        fields[key] = {"scores": preds, "params": params, "losses": losses}
        report[key] = {
            "quality": score(preds, labels, objective),
            "repeat": compare(
                losses, np.broadcast_to(losses[-1], losses.shape), "losses"
            ),
            "losses": losses[-1].tolist(),
        }
    report["gap"] = {
        k: compare(v, fields[baseline][k], k) for k, v in fields[candidate].items()
    }
    report["first_loss_ok"] = True
    if steps:
        for key, field in fields.items():
            values = field["losses"][:, 0]
            bad = ~np.isclose(values, reference, rtol=RTOL, atol=ATOL)
            if bad.any():
                i = int(bad.argmax())
                report[key]["first_loss_mismatch"] = {
                    "repeat": i,
                    "actual": float(values[i]),
                    "reference": reference,
                }
                report["first_loss_ok"] = False
    report["close"] = (
        report["first_loss_ok"]
        and all(v["first"] is None for v in report["gap"].values())
        and all(report[k]["repeat"]["first"] is None for k in keys)
    )
    classes = class_width(objective, labels.shape[1])
    if classes:
        a, b = (fields[k]["scores"][:, :classes].argmax(1) for k in keys)
        report["disagreements"] = int(np.count_nonzero(a != b))
    return report
