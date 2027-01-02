"""`mctx` with its headline policy, `gumbel_muzero_policy`, without Gumbel noise as its documentation advises for evaluation, on the Othello of Pgx, on the CPU: uniform priors and the value of one random playout to the end, written as a JAX loop. Compilation is excluded from every time.

usage: mctx_bench.py timing cpu|gpu <dir> <date> <machine> | strength <dir> <date> <machine> <processes>
"""

import functools
import multiprocessing
import os
import sys
import time

# The device is chosen before JAX loads: the GPU only for `timing gpu`, and otherwise one thread of the CPU, in this process and in the processes that it spawns.
if sys.argv[1:3] == ["timing", "gpu"]:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
else:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = (
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    )

import common
import jax
import jax.numpy as jnp
import mctx
import pgx

ENV = pgx.make("othello")
STEP = jax.jit(ENV.step)
INIT = jax.jit(ENV.init)
NOTE = "CPU only, compilation excluded"


def rollout_value(state, key):
    """The result for the player to move in `state` of a uniformly random playout."""
    player = state.current_player

    def body(carry):
        s, k = carry
        k, sub = jax.random.split(k)
        a = jax.random.categorical(sub, jnp.where(s.legal_action_mask, 0.0, -jnp.inf))
        return ENV.step(s, a), k

    final, _ = jax.lax.while_loop(lambda c: ~c[0].terminated, body, (state, key))
    return final.rewards[player]


def leaf(state, key, rollout):
    """Uniform logits over the legal actions and the value of a batch of states."""
    logits = jnp.where(state.legal_action_mask, 0.0, jnp.finfo(jnp.float32).min)
    if rollout:
        value = jax.vmap(rollout_value)(
            state, jax.random.split(key, state.current_player.shape[0])
        )
    else:
        value = jnp.zeros(state.current_player.shape, jnp.float32)
    return logits, value


def recurrent_fn(params, key, action, state, rollout):
    del params
    mover = state.current_player
    state = jax.vmap(ENV.step)(state, action)
    logits, value = leaf(state, key, rollout)
    value = jnp.where(state.terminated, 0.0, value)
    reward = state.rewards[jnp.arange(action.shape[0]), mover]
    discount = jnp.where(state.terminated, 0.0, -1.0)
    return mctx.RecurrentFnOutput(
        reward=reward, discount=discount, prior_logits=logits, value=value
    ), state


@functools.partial(jax.jit, static_argnums=(2, 3))
def search(state, key, budget, rollout):
    k1, k2 = jax.random.split(key)
    logits, value = leaf(state, k1, rollout)
    out = mctx.gumbel_muzero_policy(
        params=None,
        rng_key=k2,
        root=mctx.RootFnOutput(prior_logits=logits, value=value, embedding=state),
        recurrent_fn=functools.partial(recurrent_fn, rollout=rollout),
        num_simulations=budget,
        invalid_actions=~state.legal_action_mask,
        max_num_considered_actions=16,
        # Evaluation on perfect-information games can use gumbel_scale=0.0, says its documentation.
        gumbel_scale=0.0,
    )
    return out.action, out.search_tree


def states(positions):
    """A batch of Pgx states, one per position."""
    one = []
    for p in positions:
        s = INIT(jax.random.PRNGKey(0))
        for m in p["moves"]:
            s = STEP(s, jnp.int32(m))
        one.append(s)
    return jax.tree.map(lambda *xs: jnp.stack(xs), *one)


def compiled(state, budget, rollout):
    """The search compiled ahead of time for the shape of `state`, so that no time includes compilation."""
    return search.lower(state, jax.random.PRNGKey(0), budget, rollout).compile()


def timed(fn, state, key):
    start = time.perf_counter()
    action, _ = fn(state, key)
    action.block_until_ready()
    return action, time.perf_counter() - start


def speed(midgames, budget, rollout):
    batch = [states([p]) for p in midgames]
    fn = compiled(batch[0], budget, rollout)
    total = sum(timed(fn, s, jax.random.PRNGKey(i + 1))[1] for i, s in enumerate(batch))
    return budget * len(midgames) / total


def timing(device, directory, date, machine):
    if device == "gpu" and jax.devices()[0].platform != "gpu":
        sys.exit("mctx_bench.py: no GPU for `timing gpu`")
    library, note = (
        ("mctx", NOTE) if device == "cpu" else ("mctx-gpu", "GPU, compilation excluded")
    )
    ctx = common.Context(library, mctx.__version__, date, machine)
    midgames = common.positions(directory, "midgames-40.json")
    for budget in (800, 10_000):
        ctx.emit(
            "visits_per_second", budget, 1, speed(midgames, budget, True), note=note
        )
    ctx.emit(
        "visits_per_second_constant",
        10_000,
        1,
        speed(midgames, 10_000, False),
        note=note,
    )
    wide = states([midgames[i % len(midgames)] for i in range(256)])
    _, seconds = timed(compiled(wide, 800, True), wide, jax.random.PRNGKey(1))
    extra = "; the games of Pgx are built for accelerators" if device == "cpu" else ""
    ctx.emit("visits_per_second", 800, 256, 800 * 256 / seconds, note=note + extra)
    if device == "cpu":
        _, tree = search(states(midgames[:1]), jax.random.PRNGKey(0), 10_000, True)
        size = sum(x.nbytes for x in jax.tree.leaves(tree))
        ctx.emit(
            "bytes_per_visit",
            10_000,
            1,
            size / 10_000,
            note="the arrays of the tree; temporaries of XLA not counted",
        )


def chunk_hits(directory, indices, budget):
    """The optimal moves among the endgames of `indices`, each searched with the index of its position as its key."""
    endgames = common.positions(directory, "endgames-14.json")
    roots = [states([endgames[i]]) for i in indices]
    fn = compiled(roots[0], budget, True)
    return sum(
        common.optimal(endgames[i], int(timed(fn, r, jax.random.PRNGKey(i + 1))[0][0]))
        for i, r in zip(indices, roots)
    )


def strength(directory, date, machine, processes):
    ctx = common.Context("mctx", mctx.__version__, date, machine)
    count = len(common.positions(directory, "endgames-14.json"))
    # Each worker compiles on its first position, even in a one-position check.
    processes = min(processes, count)
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for budget in (64, 256, 1024):
            tasks = [
                (directory, list(range(p, count, processes)), budget)
                for p in range(processes)
            ]
            hits = sum(pool.starmap(chunk_hits, tasks))
            ctx.strength(budget, hits, count, note=NOTE)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["timing", ("cpu" | "gpu") as device, directory, date, machine]:
            timing(device, directory, date, machine)
        case ["strength", directory, date, machine, processes]:
            strength(directory, date, machine, int(processes))
        case _:
            sys.exit(__doc__)
