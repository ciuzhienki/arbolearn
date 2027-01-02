"""Small policy and value network for the end-to-end Othello benchmark."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pgx
from jax import lax
from othello_fit import SLOTS, _trainer, _updates, initialize, predict

__all__ = [
    "ENV",
    "SLOTS",
    "STEP",
    "_trainer",
    "_updates",
    "dataset",
    "fit",
    "initialize",
    "predict",
    "value_examples",
]

ENV = pgx.make("othello")
STEP = jax.vmap(ENV.step)
if ENV.num_actions != SLOTS:
    raise ValueError("Othello action count does not match the network")


@jax.jit
def _replay(moves):
    """Play padded histories in parallel. Never pass a padding index to Pgx."""
    initial = jax.vmap(ENV.init)(jax.random.split(jax.random.key(0), moves.shape[0]))

    def play(state, move):
        active = move >= 0
        action = jnp.where(active, move, state.legal_action_mask.argmax(-1))
        legal = state.legal_action_mask[jnp.arange(action.size), action]
        after = STEP(state, action)

        def choose(x, y):
            return jnp.where(active.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)

        return jax.tree.map(choose, after, state), legal | ~active

    return lax.scan(play, initial, moves.T)


def dataset(positions):
    """Replay the Rust solver's positions and check the legal sets before fitting."""
    moves = np.full(
        (len(positions), max(len(p["moves"]) for p in positions)), -1, np.int32
    )
    scores = np.full((len(positions), SLOTS), -2, np.float32)
    for i, p in enumerate(positions):
        moves[i, : len(p["moves"])] = p["moves"]
        for action, score in p["values"]:
            scores[i, action] = score
    roots, ok = _replay(jnp.asarray(moves))
    if not bool(ok.all()) or not np.array_equal(scores > -2, roots.legal_action_mask):
        raise ValueError("Pgx and the solved positions disagree on legal moves")
    if np.any((scores > -2).sum(-1) < 2) or np.any(roots.terminated):
        raise ValueError("expected nonterminal decisions with multiple legal moves")
    best = scores.max(-1)
    return roots, jnp.asarray(scores == best[:, None]), jnp.asarray(scores)


def value_examples(roots, scores, source):
    """Child supervision includes losses missing from the selected decision roots."""
    if source == "roots":
        return roots.observation, scores.max(-1)
    rows, actions = np.nonzero(np.asarray(roots.legal_action_mask))
    parents = jax.tree.map(lambda x: x[rows], roots)
    children = jax.jit(STEP)(parents, jnp.asarray(actions, jnp.int32))
    if not bool(jnp.all(children.current_player != parents.current_player)):
        raise ValueError("expected Othello to alternate players after each turn")
    # Solved edge utilities are in the parent's coordinates.
    child_values = -scores[rows, actions]
    if source == "tree":
        return (
            jnp.concatenate((roots.observation, children.observation)),
            jnp.concatenate((scores.max(-1), child_values)),
        )
    return children.observation, child_values


def fit(params, roots, optimal, scores, epochs, value_source):
    """Normalize optimal masks or search weights over each training root."""
    init, train = _trainer(value_source)
    target = optimal / optimal.sum(-1, keepdims=True)
    value_obs, values = value_examples(roots, scores, value_source)
    count = len(scores)
    inputs = roots.observation, roots.legal_action_mask, target, value_obs, values
    rng = np.random.default_rng(2026)

    def batches(size):
        steps = count * epochs // 32 * 32
        order = np.concatenate(
            [rng.permutation(size) for _ in range(math.ceil(steps / size))]
        )
        return jnp.asarray(order[:steps].reshape(-1, 32))

    policy_rows = batches(count)
    value_rows = (
        batches(len(values)) if value_source in ("children", "tree") else policy_rows
    )
    weights, losses = train(init(params), inputs, (policy_rows, value_rows))
    if not bool(jnp.isfinite(losses).all()):
        raise RuntimeError("non-finite training loss")
    span = min(10, len(losses))
    print(
        f"training: {count} policies, {len(values)} {value_source} value labels, {len(losses)} batches, "
        f"mean loss first/last {span}: {losses[:span].mean():.4f}/{losses[-span:].mean():.4f}"
    )
    return weights
