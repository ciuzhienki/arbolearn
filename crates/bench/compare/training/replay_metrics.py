"""Summarize host checkpoints and losses after the timed JAX fits."""

import numpy as np
from training_record import BATCH, emit, finite, flatten


def loss_window(training, steps):
    """Use the complete batches of the last epoch, as in the Rust refit."""
    window = min(training // BATCH, steps)
    if window < 1:
        raise ValueError("need at least one full training batch for a refit")
    return window


class FitHistory:
    """Keep only the two endpoints and coordinate extrema for drift checks."""

    def __init__(self, runs, window, *, export=False):
        self.times, self.warm, self.exports = [], [], []
        for elapsed, params, history in runs:
            flat = flatten(params)
            losses = finite(history, "JAX losses")
            if losses.ndim != 1 or not 0 < window <= len(losses):
                raise ValueError("invalid JAX loss window")
            if not self.times:
                cold = flat
                low, high = flat.copy(), flat.copy()
                steps = len(losses)
            else:
                if len(losses) != steps or flat.shape != cold.shape:
                    raise ValueError("inconsistent JAX fit shapes")
                np.minimum(low, flat, out=low)
                np.maximum(high, flat, out=high)
                self.warm.append(float(np.mean(losses[-window:], dtype=np.float64)))
                if export:
                    self.exports.append(flat)
            self.times.append(elapsed)
        if not self.times:
            raise ValueError("expected at least one JAX fit")

        # max_i ||x_i - y||_inf only needs each coordinate's extrema.
        def spread(reference):
            return max((high - reference).max(), (reference - low).max())

        self.first_spread = spread(cold)
        self.last_spread = spread(flat)
        self.params, self.flat, self.losses = params, flat, losses


def report_losses(name, observed, expected, training):
    if observed.shape != expected.shape:
        raise ValueError("different numbers of recorded and replayed losses")
    window = loss_window(training, len(observed))
    delta = np.abs(observed.astype(np.float64) - expected)
    worst = int(delta.argmax())
    emit(
        **{
            f"{name}_first_loss": expected[0],
            f"{name}_last_loss": expected[-1],
            f"{name}_recent_loss": np.mean(expected[-window:], dtype=np.float64),
        },
        loss_window=window,
        jax_recent_loss=np.mean(observed[-window:], dtype=np.float64),
        jax_first_loss=observed[0],
        first_loss_abs_error=delta[0],
        worst_loss_abs_error=delta[worst],
        worst_loss_step=worst,
        jax_last_loss=observed[-1],
    )


def report_objective(targets, rows, losses, window):
    """Subtract the target entropy of exactly the same updates as recent_loss."""
    if window == 0:
        return
    # Prepared rows already contain the targets drawn at each step. For an
    # indexed schedule gather only the requested window before transferring it.
    draws = targets[-window:] if rows is None else targets[rows[-window:]]
    policy = np.asarray(draws, np.float64)
    entropy = -(policy * np.log(np.where(policy > 0, policy, 1))).sum(-1).mean()
    emit(
        target_entropy=entropy,
        jax_recent_kl_plus_mse=np.mean(losses[-window:], dtype=np.float64) - entropy,
    )
