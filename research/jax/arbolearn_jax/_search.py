"""Device-resident, batched search trees for JAX. See docs/design/accelerator.md."""

import math
from collections.abc import Callable
from functools import partial
from numbers import Integral
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax

from ._backup import _back_up, _back_up_chance, _root_values
from ._bandit import _Bandit, _finish_halving
from ._inputs import _normalize, _restrict, _transition
from ._policy import (
    _best,
    _candidate_limit,
    _improve,
    _outcome,
    _prefix,
    _rank_tied,
    _row_candidates,
    _row_limits,
    _row_schedule,
    _schedule,
    _select,
    _top,
)
from ._tree import _edges, _empty, _install
from ._types import Prediction, Result, Transition


@partial(
    jax.jit,
    static_argnames=(
        "recurrent",
        "budget",
        "rule",
        "candidates",
        "reconsider",
        "c",
        "fpu",
        "transform",
        "gumbel_scale",
        "max_depth",
    ),
)
def search(
    root: Prediction,
    params: Any,
    key: Array,
    recurrent: Callable[[Any, Array, Any, Array], Transition],
    *,
    budget: int,
    row_budgets: Array | None = None,
    exclude: Array | None = None,
    rule: str = "tracking",
    candidates: int | None = 16,
    reconsider: bool = False,
    c: float | None = None,
    fpu: float = 0.2,
    transform: str = "standardized",
    gumbel_scale: float = 0.0,
    max_depth: int | None = None,
) -> Result:
    """Run one search per row, given a batched `recurrent(params, key, state, action)`.

    The recurrent function returns a `Transition` with the same prediction layout as the root. Pass `candidates=None` for budget-adaptive width or `candidates=0` to apply the interior rule at the root. Otherwise halving uses one Gumbel draw per action if `gumbel_scale` is positive. The transform sets the Q scaling for both tracking and the returned policy.
    With `rule="uct"` and `candidates=0`, the improved policy and missing Q use a uniform reference on available actions. The prior still breaks visit ties.
    With `reconsider=True` halving selects by visit count as in Mctx. An action tied on visits can reenter during the first round after a cut. The default freezes the survivor set at each cut, like the Rust planner.
    `max_depth` bounds the number of transitions from a root to a predicted leaf.
    An optional boolean `exclude` array [B, A] removes actions only at the root. A row with no remaining move returns action -1, zero visits and policy, and the original value.
    Optional `row_budgets` is an integer vector [B] clipped to [0, budget]. The static ceiling controls storage. Each row schedules halving for its own visit count.
    """
    for name, count in (
        ("budget", budget),
        ("candidates", candidates),
        ("max_depth", max_depth),
    ):
        if name != "budget" and count is None:
            continue
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    budget = int(budget)
    if budget + 1 > jnp.iinfo(jnp.int32).max:
        raise ValueError("budget leaves no room for the int32 visit sentinel")
    if max_depth == 0:
        raise ValueError("max_depth must be a positive integer")
    if max_depth is not None and max_depth >= budget:
        max_depth = None
    if not isinstance(reconsider, bool) or (reconsider and candidates == 0):
        raise ValueError("reconsider must be a boolean and requires halving")
    if transform not in ("standardized", "gumbel"):
        raise ValueError("unknown value transform")
    adaptive = candidates is None
    candidates = _candidate_limit(budget) if adaptive else int(candidates)
    if (
        gumbel_scale < 0
        or not math.isfinite(gumbel_scale)
        or (gumbel_scale and not candidates)
    ):
        raise ValueError("Gumbel noise needs halving and a finite nonnegative scale")
    if rule not in ("tracking", "uct", "puct"):
        raise ValueError("unknown allocation rule")
    if c is None:
        c = 2.0 if rule == "uct" else 1.25
    if c < 0 or not math.isfinite(c) or not math.isfinite(fpu):
        raise ValueError("invalid exploration parameters")
    root = _normalize(root)
    if exclude is not None:
        root = _restrict(root, exclude)
    batch, actions = root.legal.shape
    if row_budgets is not None:
        row_budgets = _row_limits(row_budgets, batch, budget)
    rows = jnp.arange(batch, dtype=jnp.int32)
    zeros = jnp.zeros_like(rows)
    active = root.legal.sum(-1) > 1
    stochastic = root.chance is not None
    if stochastic:
        active |= root.chance & root.legal.any(-1)
    initial = root.legal
    perturbation = 0
    if candidates:
        limit = min(candidates, actions)
        cap = (
            _row_candidates(row_budgets, limit)
            if adaptive and row_budgets is not None
            else limit
        )
        size = jnp.minimum((root.priors > 0).sum(-1), cap)
        # One draw per action is reused for candidate selection, elimination, and play.
        # Only the unperturbed prior contributes to the training target.
        order = jnp.argsort(-root.priors, stable=True)
        log_prior = jnp.log(jnp.where(root.priors > 0, root.priors, 1))
        if gumbel_scale:
            noise_key, key = jax.random.split(key)
            perturbation = gumbel_scale * jax.random.gumbel(
                noise_key, root.priors.shape, root.priors.dtype
            )
            base = log_prior + perturbation
            initial = _top(root.priors > 0, base, order, size)
        else:
            initial = _prefix(root.priors > 0, order, size)
        cuts = (
            _schedule(size, limit, budget)
            if row_budgets is None
            else _row_schedule(size, limit, budget, row_budgets)
        )

    # A decision shortlist limits the number of root children. Chance roots can sample every outcome.
    width = min(candidates, actions) if candidates and not stochastic else actions
    one_step = max_depth == 1
    skip_rounds = one_step and candidates > 0 and not stochastic and not reconsider

    def predict(i, tree, parent, action, expand):
        def evaluate():
            # Pad with a real expansion. A terminal or a finished row never feeds an illegal action to the caller.
            source = jnp.where(expand, rows, jnp.argmax(expand))
            if one_step:
                state = jax.tree.map(lambda x: x[source], root.state)
            else:
                state = jax.tree.map(
                    lambda x: x[source, parent[source]], tree.nodes.state
                )
            child, reward, discount = recurrent(
                params, jax.random.fold_in(key, i), state, action[source]
            )
            return _transition(root, child, reward, discount)

        return lax.cond(
            expand.any(),
            evaluate,
            lambda: Transition(
                root, jnp.zeros_like(root.value), jnp.zeros_like(root.value[:, 0])
            ),
        )

    def root_edges(tree):
        return tree.edges(root, rows) if one_step else _edges(tree, rows, zeros)

    def visit(i, carry):
        tree, live = carry
        enabled = active if row_budgets is None else active & (i < row_budgets)
        edges = root_edges(tree)
        if skip_rounds:
            # All unvisited candidates have the same completed value. The first pass depends only on the fixed prior and draw.
            priorities = base if gumbel_scale else root.priors
            action = _best(priorities, live & (edges.visits == 0), root.priors)
        elif candidates:
            if reconsider and cuts is not None:
                # Delay each cut by one round of its new width. During that round the previous survivors compete again on each tie. The winners then lead by exactly one visit.
                delay = i - cuts[..., 0]
                ready = ((cuts[..., 0] >= 0) & (delay == cuts[..., 1])).any(-1)
                leaders = edges.visits == edges.visits.max(-1, keepdims=True)
                live &= ~ready[:, None] | leaders
            fewest = jnp.where(live, edges.visits, budget + 1).min(-1, keepdims=True)
            tied = live & (edges.visits == fewest)
            if transform == "standardized":
                score = _rank_tied(tree, edges, tied, log_prior)
            else:
                _, score = _improve(tree, edges, transform, tied)
            score = score + perturbation
            if cuts is not None and not reconsider:
                survivors = jnp.where(cuts[..., 0] == i, cuts[..., 1], limit).min(-1)
                live = lax.cond(
                    (survivors < limit).any(),
                    lambda: _top(live, score, order, survivors),
                    lambda: live,
                )
            # Cuts occur only between complete rounds, when every survivor is tied.
            action = _best(score, live & tied, root.priors)
        else:
            action = _select(tree, edges, rule, c, fpu, transform)

        if stochastic:
            action = jnp.where(root.chance, _outcome(edges), action)

        if one_step:
            # With halving and fixed returns we only need the first visit to each candidate. Other rows and rules still allocate one visit at a time.
            if skip_rounds:
                enabled &= i < size
            expand = enabled & (edges.visits[rows, action] == 0)
            step = predict(i, tree, None, action, expand)
            return tree.visit(root, rows, action, step, enabled, expand), live

        def next_child(node, action, depth):
            link = tree.children[rows, node, action]
            if row_budgets is not None:
                # Descent gathers even for stationary rows. Mask each read so it cannot reactivate a completed row and overwrite its child during backup.
                link = jnp.where(enabled, link, 0)
            return node, action, link, depth

        def descend(path):
            node, action, link, depth = path
            child = jnp.maximum(link, 0)
            edges = _edges(tree, rows, child)
            selected = _select(tree, edges, rule, c, fpu, transform)
            if stochastic:
                selected = jnp.where(
                    tree.nodes.chance[rows, child], _outcome(edges), selected
                )
            if max_depth is not None:
                depth = depth + (link > 0).astype(jnp.int32)
            return next_child(
                jnp.where(link > 0, child, node),
                jnp.where(link > 0, selected, action),
                depth,
            )

        root_action = action
        depth = None if max_depth is None else jnp.ones_like(rows)
        path = next_child(zeros, action, depth)
        if max_depth == 2:
            # A negative or absent link already masks the row in descend.
            parent, action, link, depth = descend(path)
        else:
            parent, action, link, depth = lax.while_loop(
                lambda path: (path[2] > 0).any(), descend, path
            )
        old = jnp.abs(link)
        expand = enabled & (old == 0)

        step = predict(i, tree, parent, action, expand)
        prediction = step.child
        # A horizon leaf is still a noisy estimate. Cache it without descending again.
        sample = expand & prediction.legal.any(-1)
        descendable = sample if max_depth is None else sample & (depth < max_depth)
        tree, child = _install(
            tree,
            rows,
            i,
            parent,
            action,
            step,
            old,
            expand,
            descendable,
            masked=row_budgets is not None,
        )
        if stochastic:
            return _back_up_chance(tree, rows, child, enabled, sample, max_depth), live
        if transform == "standardized":
            player = tree.nodes.player[rows, parent]
            observed = (
                step.reward[rows, player]
                + step.discount * prediction.value[rows, player]
            )
            tree = tree._replace(
                noise=tree.noise.observe(
                    sample, observed, tree.value[rows, parent, player]
                ),
            )
        return _back_up(tree, rows, child, enabled, root_action, max_depth), live

    tree = _Bandit.empty(root) if one_step else _empty(root, width, max_depth, budget)
    if budget:
        steps = min(budget, limit) if skip_rounds else budget
        if row_budgets is not None:
            steps = jnp.minimum(steps, jnp.where(active, row_budgets, 0).max())
        tree, _ = lax.fori_loop(0, steps, visit, (tree, initial))
    if skip_rounds:
        tree = _finish_halving(
            tree,
            root,
            rows,
            active,
            initial,
            cuts,
            order,
            perturbation,
            transform,
            budget if row_budgets is None else row_budgets,
        )
    edges = root_edges(tree)
    most = jnp.where(initial, edges.visits, -1).max(-1, keepdims=True)
    eligible = initial & (edges.visits == most)
    # UCT explores the entire legal support. Give each move the same
    # reference weight for training and missing Q only. Allocation and
    # action ties still use the original prior, as do chance rows.
    readout = root
    if rule == "uct" and not candidates:
        prior = root.legal.astype(root.priors.dtype)
        if stochastic:
            prior = jnp.where(root.chance[:, None], root.priors, prior)
        readout = root._replace(priors=prior)
        edges = edges._replace(prior=prior)
    policy, score = _improve(tree, edges, transform, eligible)
    score = score + perturbation
    visited = edges.visits > 0
    if candidates or rule != "tracking":
        action = _best(score if candidates else root.priors, eligible, root.priors)
    else:
        eligible = jnp.where(visited.any(-1, keepdims=True), visited, root.legal)
        action = _best(policy, eligible, root.priors)
    if stochastic:
        action = jnp.where(root.chance, -1, action)
        policy = jnp.where(root.chance[:, None], root.priors, policy)
    if one_step:
        q = tree.q
    elif stochastic:
        q = tree.q[rows[:, None], jnp.abs(tree.children[:, 0])]
    else:
        q = tree.root_q
    value, target, qvalues = _root_values(q, readout, edges.visits, policy)
    return Result(
        jnp.where(root.legal.any(-1), action, -1),
        edges.visits,
        value,
        policy,
        target,
        qvalues,
    )
