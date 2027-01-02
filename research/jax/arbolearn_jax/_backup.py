"""Specialize backup at trace time so deterministic trees store one scalar per edge."""

import jax.numpy as jnp
from jax import lax

from ._policy import _action_sum, _mixed


def _increment(mean, sample, count):
    # Opposite finite returns can overflow the difference. At the first visit the old mean is zero, thereafter count is at least two.
    delta = 0.5 * sample - 0.5 * mean
    return (delta / jnp.maximum(count, 1)) * 2


def _reverse_path(update, start, max_depth):
    # Each active path has at least one edge. Finished rows read the zero slot, with zero reward and unit discount. For two transitions a masked second update avoids both loop checks on the device.
    first = update(start)
    if max_depth == 2:
        return update(first)
    return lax.while_loop(lambda x: x[1].any(), update, first)


def _back_up(tree, rows, child, active, root_action, max_depth):
    # Carry all players' returns up the path, storing just the coordinate used at each decision.
    # A row at the root sees zero reward and unit discount until the last row finishes.
    def update(carry):
        node, live, result, count, q = carry
        result = tree.reward[rows, node] + tree.discount[rows, node, None] * result
        count = count.at[rows, node].add(live.astype(jnp.int32))
        parent = tree.parent[rows, node]
        player = tree.nodes.player[rows, parent]
        # Online means keep repeated identical returns exact even when visit counts differ. Inactive rows must leave the root sentinel untouched.
        increment = _increment(q[rows, node], result[rows, player], count[rows, node])
        q = q.at[rows, node].add(jnp.where(live, increment, 0))
        return parent, live & (parent != 0), result, count, q

    start = child, active, tree.value[rows, child], tree.count, tree.q
    _, _, result, count, q = _reverse_path(update, start, max_depth)
    # Only the root policy needs every player's returns for each action.
    link = jnp.abs(tree.children[rows, 0, root_action])
    increment = _increment(
        tree.root_q[rows, root_action], result, count[rows, link, None]
    )
    root_q = tree.root_q.at[rows, root_action].add(
        jnp.where(active[:, None], increment, 0)
    )
    return tree._replace(count=count, q=q, root_q=root_q)


def _back_up_chance(tree, rows, child, active, sample, max_depth):
    """Recompute current edge values for all players, including stochastic afterstates.

    A new outcome can change the probability-weighted mean of every earlier visit through a chance node. An additive sample backup would miss that correction.
    """

    def update(carry):
        node, live, value, count, q, observed, pending, noise = carry
        parent = tree.parent[rows, node]
        chance = tree.nodes.chance[rows, parent]
        reward = tree.reward[rows, node]
        discount = tree.discount[rows, node, None]
        evaluation = tree.value[rows, parent]

        # Compare a fresh prediction with its nearest decision ancestor, skipping any chance nodes and composing the intervening rewards and discounts.
        observed = reward + discount * observed
        record = pending & ~chance
        player = tree.nodes.player[rows, parent]
        noise = noise.observe(record, observed[rows, player], evaluation[rows, player])

        # The root is the zero slot for absent links. Never update its incoming edge.
        count = count.at[rows, node].add(live.astype(jnp.int32))
        edge = reward + discount * value
        q = q.at[rows, node].set(jnp.where(live[:, None], edge, 0))
        links = jnp.abs(tree.children[rows, parent])
        indices = rows[:, None], links
        visits = count[indices]
        weights = jnp.where(chance[:, None], tree.nodes.priors[rows, parent], visits)
        updated = _mixed(evaluation, q[indices], visits, weights)
        return (
            parent,
            live & (parent != 0),
            jnp.where(live[:, None], updated, value),
            count,
            q,
            observed,
            pending & chance & (parent != 0),
            noise,
        )

    leaf = tree.value[rows, child]
    start = (
        child,
        active,
        leaf,
        tree.count,
        tree.q,
        leaf,
        sample,
        tree.noise,
    )
    # Keep the probability reduction in the same loop body at every depth. Splitting out the first iteration can make the CPU compiler round it differently. Short fixed paths can avoid the batch-wide termination checks altogether.
    if max_depth in (2, 3):
        end = lax.fori_loop(
            0, max_depth, lambda _, carry: update(carry), start, unroll=False
        )
    else:
        end = lax.while_loop(lambda carry: carry[1].any(), update, start)
    _, _, _, count, q, _, _, noise = end
    return tree._replace(
        count=count,
        q=q,
        noise=noise,
    )


def _root_values(q, root, visits, policy):
    """Return the search mean, training target and completed Q in player coordinates."""
    known = visits > 0
    mixed = _mixed(root.value, q, visits, root.priors)
    completed = jnp.where(known[:, :, None], q, mixed[:, None, :])
    completed = jnp.where(root.legal[:, :, None], completed, 0)
    value = _mixed(root.value, q, visits, visits)
    target = _action_sum(policy[:, :, None] * completed)
    target = jnp.where(root.legal.any(-1, keepdims=True), target, root.value)
    if root.chance is not None:
        weights = jnp.where(known, root.priors, 0)
        mass = _action_sum(weights)[:, None]
        mean = _action_sum(weights[:, :, None] * q) / jnp.where(mass > 0, mass, 1)
        mean = jnp.where(mass > 0, mean, root.value)
        value = jnp.where(root.chance[:, None], mixed, value)
        target = jnp.where(root.chance[:, None], mean, target)
    # A probability sum one rounding unit above one can overflow even when every return is the same finite number.
    bound = jnp.finfo(q.dtype).max
    return value, jnp.clip(target, -bound, bound), completed
