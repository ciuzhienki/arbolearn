"""Storage for batched trees. Only parents need a state, priors, and outgoing links."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ._policy import _Edges, _Noise
from ._types import Prediction


class _Nodes(NamedTuple):
    state: Any
    player: Array
    priors: Array  # A negative entry marks an illegal slot.
    chance: Array | None


class _Tree(NamedTuple):
    nodes: _Nodes
    value: Array  # All nodes, including terminal and horizon leaves.
    # Per-row cursors when only a prefix can hold parents.
    free: tuple[Array, Array] | None
    parent: Array
    children: Array  # Positive for active nodes, negative for leaves, zero if absent.
    reward: Array
    discount: Array
    count: Array  # Visits through each incoming edge. Slot zero stays empty.
    q: Array  # Edge means for the parent player, or all players with chance nodes.
    root_q: Array | None  # Only needed when non-root edges have scalar means.
    noise: _Noise


def _pack(p: Prediction) -> _Nodes:
    # Legal actions can have a zero prior. Reserve a negative weight for padding.
    return _Nodes(p.state, p.player, jnp.where(p.legal, p.priors, -1), p.chance)


def _node_capacity(actions, width, max_depth, budget):
    """Bound the number of addressable nodes, counting the root exactly once."""
    if max_depth == 0:
        return 1
    if max_depth is None or width >= budget:
        return budget + 1
    if actions == 1:
        return min(max_depth, budget) + 1
    # At most logarithmically many terms even with a very distant horizon.
    subtree = 1
    for _ in range(max_depth - 1):
        subtree = 1 + actions * subtree
        if width * subtree >= budget:
            return budget + 1
    return 1 + width * subtree


def _empty(root, width, max_depth, budget):
    batch, actions = root.legal.shape
    capacity = _node_capacity(actions, width, max_depth, budget)
    parents = capacity
    free = None
    if max_depth is not None:
        parents = _node_capacity(actions, width, max_depth - 1, budget)
        if parents < capacity:
            free = jnp.ones(batch, jnp.int32), jnp.full(batch, capacity - 1, jnp.int32)
    shape = (batch, capacity)
    interior = (batch, parents)

    def slots(x):
        return jnp.zeros((*interior, *x.shape[1:]), x.dtype).at[:, 0].set(x)

    return _Tree(
        nodes=jax.tree.map(slots, _pack(root)),
        value=jnp.zeros((*shape, root.value.shape[1]), root.value.dtype)
        .at[:, 0]
        .set(root.value),
        free=free,
        parent=jnp.zeros(shape, jnp.int32),
        children=jnp.zeros((*interior, actions), jnp.int32),
        reward=jnp.zeros((*shape, root.value.shape[1]), root.value.dtype),
        discount=jnp.zeros(shape, root.value.dtype).at[:, 0].set(1),
        count=jnp.zeros(shape, jnp.int32),
        q=jnp.zeros(
            shape if root.chance is None else (*shape, root.value.shape[1]),
            root.value.dtype,
        ),
        root_q=jnp.zeros((batch, actions, root.value.shape[1]), root.value.dtype)
        if root.chance is None
        else None,
        noise=_Noise.empty(batch, root.value.dtype),
    )


def _install(
    tree, rows, i, parent, action, step, old, expand, descendable, *, masked=False
):
    """Claim a fresh slot only for rows that expand, keeping previous leaves intact."""
    free = tree.free
    if free is not None:
        # A row adds at most one node per visit and each edge expands only once. The two ends cannot cross until every legal allocation is exhausted.
        low, high = free
        slot = jnp.where(
            expand, jnp.where(descendable, low, high), tree.parent.shape[1]
        )
        free = low + descendable, high - (expand & ~descendable)
    else:
        # The unrestricted layout reserves a column per visit for every row.
        slot = jnp.asarray(i + 1, jnp.int32)

    def install(array, value):
        if free is None:
            return array.at[:, slot].set(value)
        # A leaf can lie past the smaller parent arrays. Repeated visits and padding write past every array.
        return array.at[rows, slot].set(value, mode="drop")

    child = jnp.where(expand, slot, old)
    link = jnp.where(descendable, child, -child)
    if masked:
        # A row past its budget supplies a zero link even when the selected action already has a child.
        action = jnp.where(expand, action, tree.children.shape[-1])
    tree = tree._replace(
        nodes=jax.tree.map(install, tree.nodes, _pack(step.child)),
        value=install(tree.value, step.child.value),
        free=free,
        parent=install(tree.parent, parent),
        children=tree.children.at[rows, parent, action].set(
            link, mode="drop" if masked else None
        ),
        reward=install(tree.reward, step.reward),
        discount=install(tree.discount, step.discount),
    )
    return tree, child


def _edges(tree, rows, node):
    # Each non-root node owns its unique incoming edge. The root has none, so missing links read zeros.
    children = jnp.abs(tree.children[rows, node])
    player = tree.nodes.player[rows, node]
    indices = (rows[:, None], children)
    weight = tree.nodes.priors[rows, node]
    return _Edges(
        weight >= 0,
        jnp.maximum(weight, 0),
        tree.count[indices],
        tree.q[indices]
        if tree.nodes.chance is None
        else tree.q[(*indices, player[:, None])],
        tree.value[rows, node, player],
    )
