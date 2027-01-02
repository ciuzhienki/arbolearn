"""Prepare a new policy or update the critic on an existing policy."""

import numpy as np


def native_calls(label, selector, frozen, pair, config):
    """Keep the frozen selectors out of all timed calls."""

    def cases(prefix, workers):
        teacher = selector.prepare(workers=workers, **config)
        result = [
            (
                prefix + "_select_evaluate",
                lambda: pair.prepare(workers=workers, **config),
            ),
        ]
        optional = label.startswith("previous_")
        if not optional or hasattr(teacher, "critic_values"):
            result.append(
                (
                    prefix + "_critic_values",
                    lambda: (teacher.critic_values(frozen, arrays=True),),
                )
            )
        if not optional or hasattr(teacher, "with_critic"):
            result.append((prefix + "_evaluate", lambda: teacher.with_critic(frozen)))
        return result

    calls = cases(label, 1)
    if label.endswith("cpu"):
        calls.extend(cases(label + "_4", 4))
    return calls


def critic_calls(policy, scores, mask):
    """Separate returning the policy from the cost of reading one status per row."""
    import jax
    import jax.numpy as jnp

    def evaluate(pi, q, legal):
        mass = jnp.sum(pi, axis=1)
        covered = jnp.all(legal | (pi == 0), axis=1)
        mean = jnp.sum(pi * jnp.where(legal, q, 0.0), axis=1) / mass
        valid = covered & (jnp.abs(mass - 1.0) <= 1e-10) & jnp.isfinite(mean)
        return mean, valid

    @jax.jit
    def both(pi, q, legal):
        mean, valid = evaluate(pi, q, legal)
        return pi, jnp.where(valid, mean, jnp.nan)

    @jax.jit
    def checked(pi, q, legal):
        mean, valid = evaluate(pi, q, legal)
        return mean, valid.astype(jnp.uint32)

    inputs = jax.block_until_ready(jax.device_put((policy, scores, mask)))

    def reuse(host):
        mean, status = checked(*inputs)
        if host:
            # Queue the status transfer immediately. Only the means
            # must stay on the device and be ready when we return.
            if not np.all(jax.device_get(status)):
                raise AssertionError("invalid fixed policy or critic")
            mean.block_until_ready()
        else:
            jax.block_until_ready((mean, status))
        return inputs[0], mean

    def values():
        mean, status = jax.device_get(checked(*inputs))
        if not np.all(status):
            raise AssertionError("invalid fixed policy or critic")
        return (mean,)

    return [
        ("jax_critic_values", values),
        ("jax_evaluate", lambda: jax.block_until_ready(both(*inputs))),
        ("jax_reuse", lambda: reuse(False)),
        ("jax_checked", lambda: reuse(True)),
    ]
