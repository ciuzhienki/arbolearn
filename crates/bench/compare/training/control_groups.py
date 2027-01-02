"""Grouped control training, resident inputs and loss synchronization."""


def deferred_losses(
    spec, *, backend="gpu", transfer=False, static=False, peer="rolling"
):
    """Only a resident rolling fit can submit groups without waiting."""
    defer = spec.get("defer_losses", False)
    if type(defer) is not bool:
        raise ValueError("defer_losses must be a boolean")
    if defer:
        steps, width = spec.get("steps"), spec.get("group_steps")
        if (
            spec.get("engine") != "rolling"
            or peer != "rolling"
            or spec.get("boundary") != "fit"
            or type(steps) is not int
            or type(width) is not int
            or steps < 1
            or width < 1
            or steps % width
            or backend != "gpu"
            or transfer is not False
            or static
        ):
            raise ValueError(
                "deferred losses require a grouped resident rolling GPU fit"
            )
    return defer


def check_residency(record):
    return deferred_losses(
        record["problem"]["spec"],
        backend=record.get("backend"),
        transfer=record.get("model_transfer", False),
        static=record.get("jax_static", False),
    )


def split_groups(batches, steps, width, by_step):
    """Slice host arrays once, including the optional global Adam schedule."""
    import jax

    if type(width) is not int or width < 1 or steps % width or by_step:
        raise ValueError("expected equal groups of resident training batches")
    return tuple(
        jax.tree.map(lambda x, start=i: x[start : start + width], batches)
        for i in range(0, steps, width)
    )


def group_controls(spec, schedule):
    """Prepare the global f32 schedule before splitting it across resident groups."""
    import numpy as np

    steps, sync = spec["steps"], spec["sync"]
    rate = np.float32(spec["rate"])
    if (
        schedule.shape != (steps, 2)
        or schedule.dtype != np.float32
        or not np.all(np.isfinite(schedule) & (schedule > 0))
        or not 0 < sync < 2**64
        or not (rate > 0 and np.isfinite(rate))
    ):
        raise ValueError("invalid grouped Adam controls")
    controls = np.empty((steps, 4), dtype=np.float32)
    controls[:, 0] = rate
    controls[:, 1] = schedule[:, 1]
    controls[:, 2] = np.float32(1e-5) * schedule[:, 0]
    controls[:, 3] = 0
    if sync <= steps:
        controls[sync - 1 :: sync, 3] = 1
    return controls
