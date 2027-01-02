"""Rotate root target timings and compare equivalent interfaces on one backend."""

import statistics

import numpy as np
from _timing import milliseconds, p95


def expected_pairs(engine, cases, *, double, prepare_only, values_only):
    """Fix the backend, worker count and return boundary before timing."""
    fresh, ready, resident = {
        "cuda": ("cuda", "cuda_ready_host", "cuda"),
        "cpu": ("rust", "rust_ready", "cpu"),
        "cpu_4": ("rust_4", "rust_ready_4", "cpu_4"),
    }[engine]
    expected = {}
    if not prepare_only:
        outputs = 1 if values_only else 2
        expected[fresh, "jax_host"] = cases * outputs
        expected[ready, "jax_ready_host"] = cases * outputs
    if double and not values_only:
        expected[resident + "_select_evaluate", "jax_select_evaluate"] = cases
        expected[resident + "_critic_values", "jax_critic_values"] = cases
        expected[resident + "_evaluate", "jax_checked"] = cases
    return expected


def time_calls(
    calls,
    reference,
    scratch,
    repetitions,
    summary=None,
    spread=False,
    order_seed=20261222,
    *,
    grouped=False,
):
    def verify(key, actual):
        if grouped:
            for snapshot, expected in zip(actual, reference, strict=True):
                check(snapshot, expected)
        else:
            expected = reference[-1:] if key.endswith("_critic_values") else reference
            check(actual, expected)

    def check(actual, expected):
        if hasattr(actual, "targets"):
            # Only preparation is timed. Verify the entire snapshot after synchronization.
            actual = actual.targets(arrays=True)
        for x, y in zip(actual, expected, strict=True):
            x = np.asarray(x)
            if x.shape != y.shape:
                raise AssertionError((x.shape, y.shape))
            tmp = scratch.reshape(-1)[: x.size].reshape(x.shape)
            np.subtract(x, y, out=tmp)
            np.abs(tmp, out=tmp)
            if not tmp.max() <= 2e-12:
                raise AssertionError(f"max error {tmp.max()}")

    for key, run in calls:
        verify(key, run())
    timings = {key: [] for key, _ in calls}
    rng = np.random.default_rng(order_seed)
    for _ in range(repetitions):
        # Rotation alone preserves the predecessor of almost every call.
        for i in rng.permutation(len(calls)):
            key, run = calls[i]
            elapsed, out = milliseconds(run)
            timings[key].append(elapsed)
            verify(key, out)
            del out
    medians = {k: statistics.median(v) for k, v in timings.items()}
    if spread:
        medians.update({f"p95_{k}": p95(v) for k, v in timings.items()})
    if summary is not None:
        # With --cuda the CPU controls are informative but the JAX
        # computation runs on the GPU. Compare like devices only.
        gpu = "cuda" in medians or "cuda_evaluate" in medians
        for label in ("cuda",) if gpu else ("rust", "rust_4"):
            summary.record(medians, label, "jax_host")
        summary.record(medians, "cuda" if "cuda" in medians else "rust", "previous")
        summary.record(
            medians,
            "cuda_ready_host" if "cuda" in medians else "rust_ready",
            "previous_ready",
        )
        if not gpu:
            summary.record(medians, "rust_4", "previous_4")
            summary.record(medians, "rust_ready_4", "previous_ready_4")
        for label in ("cuda",) if gpu else ("cpu", "cpu_4"):
            for op in ("select_evaluate", "critic_values", "evaluate"):
                summary.record(medians, f"{label}_{op}", f"previous_{label}_{op}")
            summary.record(medians, f"{label}_evaluate", "jax_checked")
            for op in ("select_evaluate", "critic_values"):
                summary.record(medians, f"{label}_{op}", f"jax_{op}")
        for label in ("cuda_ready_host",) if gpu else ("rust_ready", "rust_ready_4"):
            summary.record(medians, label, "jax_ready_host")
    return " ".join(f"{k}={v:.4f}" for k, v in medians.items())
