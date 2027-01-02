"""Compare arbitrary Python states, a fixed Rust table, and a JAX recurrent model.

Run from the checkout with PYTHONPATH=research/jax:examples/accelerator.
Use --native-only to check against the uncached Python rules without JAX. This needs only examples/accelerator on the path.
"""

import argparse
from functools import partial

import numpy as np
import take_away
from _timing import (
    compare_calls,
    milliseconds,
    planning_reference,
    rust_call,
    search_gate,
    search_matrix,
    selected_calls,
)
from arbolearn_native import ArrayPrediction, ArrayTransition, Recurrent, Table


def numpy_model(starts, workers=1):
    def predict(state):
        n, player = state.T
        legal = n[:, None] > np.arange(2)
        black = np.where(n == 0, 2 * player - 1, 0)
        return ArrayPrediction(
            state, player, np.column_stack([black, -black]), legal, legal.astype(float)
        )

    def play(batch):
        state = batch.state.copy()
        state[:, 0] -= batch.action.astype(state.dtype) + 1
        state[:, 1] = 1 - state[:, 1]
        child = predict(state)
        return ArrayTransition(child, np.zeros_like(child.value), np.ones(len(state)))

    return Recurrent.from_columns(
        predict(np.asarray(starts, dtype=np.int32)), play, workers=workers
    )


def structured_model(starts):
    def predict(stones, player):
        legal = stones[:, None] > np.arange(2)
        black = np.where(stones == 0, 2 * player - 1, 0)
        return ArrayPrediction.from_logits(
            (stones, player),
            player,
            np.column_stack([black, -black]),
            legal,
            np.where(legal, 0.0, 1e6),
        )

    def play(batch):
        stones, player = batch.state
        child = predict(stones - batch.action.astype(stones.dtype) - 1, 1 - player)
        return ArrayTransition(child, np.zeros_like(child.value), np.ones(len(stones)))

    n, side = np.asarray(starts, dtype=np.int32).T
    return Recurrent.from_columns(
        predict(n, side.astype(np.int8)), play, structured=True
    )


def jax_call(batch, budget):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search

    root = take_away.predict(
        8 + jnp.arange(batch, dtype=jnp.int32) % 8,
        jnp.zeros(batch, jnp.int32),
        double=True,
    )
    key = jax.random.key(0)
    play = partial(take_away.play, double=True)
    jax.block_until_ready((root, key))

    def compiled():
        return jax.device_get(search(root, None, key, play, budget=budget))

    return compiled


def compare(
    batch,
    budget,
    repeat,
    workers,
    cuda,
    native_only=False,
    *,
    spread=False,
    comparison=None,
):
    setup, table = milliseconds(lambda: Table(take_away.states()))
    starts = [(8 + i, 0) for i in range(8)]
    extra, callback = milliseconds(
        lambda: take_away.callback_model(starts, cache=False)
    )
    shared, cached = milliseconds(lambda: take_away.callback_model(starts))
    array_setup, vectors = milliseconds(lambda: numpy_model(starts))
    tree_setup, nested = milliseconds(lambda: structured_model(starts))
    indices = [i % 8 for i in range(batch)]
    options = {"budget": budget}
    table_rows = [2 * (8 + i) for i in indices]
    parallel = []
    tables = [("table", rust_call(table, table_rows, options))]
    freeze, enumerated = milliseconds(
        lambda: cached.materialize(
            32, workers=workers if cuda is None else 1, cuda=cuda
        )
    )
    print(f"materialize callback into table {freeze:.3f} ms", flush=True)
    tables.append(("materialized", rust_call(enumerated, indices, options)))
    if workers > 1:
        elapsed, parallel_arrays = milliseconds(lambda: numpy_model(starts, workers))
        array_setup += elapsed
        parallel.append(
            (f"arrays/{workers}", rust_call(parallel_arrays, indices, options))
        )
        elapsed, more = milliseconds(
            lambda: take_away.callback_model(starts, workers=workers)
        )
        shared += elapsed
        parallel.append((f"cached/{workers}", rust_call(more, indices, options)))
        elapsed, larger = milliseconds(
            lambda: Table(take_away.states(), workers=workers)
        )
        setup += elapsed
        tables.append((f"table/{workers}", rust_call(larger, table_rows, options)))
    if cuda is not None:
        elapsed, device = milliseconds(lambda: Table(take_away.states(), cuda=cuda))
        setup += elapsed
        tables.append(("CUDA", rust_call(device, table_rows, options)))
    reference = []
    if native_only:
        # The uncached Python rules come first and serve as the reference.
        tables.append(
            ("table lists", rust_call(table, table_rows, options, lists=True))
        )
    else:
        reference.append(("JAX", jax_call(batch, budget)))
    compare_calls(
        f"take-away budget={budget}",
        selected_calls(
            [
                *reference,
                ("callback", rust_call(callback, indices, options)),
                ("arrays", rust_call(vectors, indices, options)),
                ("cached", rust_call(cached, indices, options)),
                *parallel,
                *tables,
                ("structured", rust_call(nested, indices, options)),
            ],
            comparison,
        ),
        setup + extra + shared + array_setup + tree_setup + freeze,
        repeat,
        atol=1e-12,
        spread=spread or comparison is not None,
        comparison=comparison,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, nargs="+", default=[1, 16, 128, 512, 2048])
    cli.add_argument("--budget", type=int, nargs="+", default=[8, 32, 128])
    cli.add_argument("--repeat", type=int, default=7)
    cli.add_argument(
        "--workers",
        type=int,
        default=4,
        help="also time cached and table parallel search",
    )
    cli.add_argument("--cuda", type=int, help="also time the native table on this GPU")
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="use the Python rules as the reference without loading JAX",
    )
    cli.add_argument("--spread", action="store_true")
    search_gate(cli, "arrays cached/4 table/4")
    args = cli.parse_args()
    if min(*args.batch, args.repeat, args.workers) < 1 or min(args.budget) < 0:
        cli.error(
            "use positive batches, worker counts, repetitions and nonnegative budgets"
        )
    if args.native_only:
        print(
            "f64, Rust CPU (1 worker unless marked), reference from uncached Python rules"
        )
    with search_matrix(cli, args) as comparison, planning_reference(args):
        for batch in args.batch:
            for budget in args.budget:
                compare(
                    batch,
                    budget,
                    args.repeat,
                    args.workers,
                    args.cuda,
                    args.native_only,
                    spread=args.spread,
                    comparison=comparison,
                )


if __name__ == "__main__":
    main()
