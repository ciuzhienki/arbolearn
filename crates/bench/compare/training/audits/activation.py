"""Measure local sensitivity of a scalar loss to ReLU derivative masks.

Both weight trees are evaluated by the same oracle on the same minibatch.
Switch *only* the derivative in each direction, including at exact zero.
This does not reconstruct another trainer's internal masks or Adam state.
"""

import math


def build(loss):
    """Compile a probe for loss(parameters, batch, relu) with a fixed call order."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    @jax.custom_jvp
    def gated(x, mask):
        return jax.nn.relu(x)

    @gated.defjvp
    def derivative(inputs, tangents):
        x, mask = inputs
        return gated(x, mask), jnp.where(mask, tangents[0], 0)

    def objective(params, batch, reference):
        masks = []
        zeros = []

        def activate(x):
            i = len(masks)
            masks.append(x > 0)
            zeros.append(x == 0)
            if reference is None:
                return jax.nn.relu(x)
            if i >= len(reference) or x.shape != reference[i].shape:
                raise ValueError("misaligned derivative masks")
            return gated(x, reference[i])

        value = loss(params, batch, activate)
        if not masks or (reference is not None and len(reference) != len(masks)):
            raise ValueError("missing or unused derivative masks")
        return value, (tuple(masks), tuple(zeros))

    @jax.jit
    def evaluate(params, batch, reference=None):
        with jax.default_matmul_precision("highest"):
            return jax.value_and_grad(objective, has_aux=True)(params, batch, reference)

    def norm(first, second=None):
        # Compare components before reducing and sum on the host in double.
        def square(x, y):
            z = np.asarray(x, np.float64)
            if y is not None:
                z = z - np.asarray(y, np.float64)
            return np.sum(z * z)

        pairs = zip(
            first, second if second is not None else [None] * len(first), strict=True
        )
        return math.sqrt(math.fsum(square(x, y) for x, y in pairs))

    def assess(a, b, batch):
        if jax.tree.structure(a) != jax.tree.structure(b):
            raise ValueError("parameter structures disagree")
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError("parameter shapes or dtypes disagree")
        (ya, (ma, za)), native_a = evaluate(a, batch)
        (yb, (mb, zb)), native_b = evaluate(b, batch)

        def host(tree):
            return jax.tree.leaves(jax.device_get(tree))

        def fixed(params, reference, expected, gates):
            (value, observed), grad = evaluate(params, batch, reference)
            if not math.isfinite(float(value)):
                raise ValueError("non-finite gate audit")
            if not bool(value == expected) or any(
                not np.array_equal(x, y)
                for x, y in zip(host(observed), gates, strict=True)
            ):
                raise ValueError(
                    "changing only the derivative changed the forward computation"
                )
            return host(grad)

        # Use the *same executable* for all four corners. Compare each
        # diagonal with the ordinary autodiff executable as a control.
        gates_a = host((ma, za))
        gates_b = host((mb, zb))
        ga = fixed(a, ma, ya, gates_a)
        gb = fixed(b, mb, yb, gates_b)
        ga_b = fixed(a, mb, ya, gates_a)
        gb_a = fixed(b, ma, yb, gates_b)
        metrics = {
            "loss_a": float(ya),
            "loss_b": float(yb),
            "grad_a_l2": norm(ga),
            "grad_b_l2": norm(gb),
            "delta_l2": norm(ga, gb),
            "control_a_l2": norm(ga, host(native_a)),
            "control_b_l2": norm(gb, host(native_b)),
            "switch_a_l2": norm(ga, ga_b),
            "switch_b_l2": norm(gb, gb_a),
            "common_a_l2": norm(ga, gb_a),
            "common_b_l2": norm(ga_b, gb),
        }
        if not all(map(math.isfinite, metrics.values())):
            raise ValueError("non-finite gate audit")
        flips = [
            x != y for x, y in zip(gates_a[: len(ma)], gates_b[: len(mb)], strict=True)
        ]
        edge = zip(flips, gates_a[len(ma) :], gates_b[len(mb) :], strict=True)
        return {
            **metrics,
            "sites": [x.size for x in ma],
            "flips": [int(x.sum()) for x in flips],
            "at_zero": [int((diff & (zx | zy)).sum()) for diff, zx, zy in edge],
        }

    return assess
