"""Rebuild and search the same changing finite model from NumPy in Rust and JAX.

Run from the checkout with PYTHONPATH=research/jax:crates/bench/compare/python for the JAX comparison.
Use --native-only for a differential check against Rust search on reconstructed Python rows.
"""

import argparse
import statistics
from functools import partial

import numpy as np
from _timing import check, milliseconds
from arbolearn_native import Table
from completion import TOLERANCE, task


def breakdown(inputs, ids, options, workers, compare_jax, expected, args):
    """Isolate input snapshots and packing. Also measure full calls starting from ready models."""
    from arbolearn_native._native import NativeTable
    from arbolearn_native._table import _table_columns

    snapshots = list(map(_table_columns, inputs))
    models = [Table.from_columns(**x, workers=workers, cuda=args.cuda) for x in inputs]

    def search_table(model):
        return model.search(ids, arrays=True, **options)

    def rebuild(i):
        return search_table(
            Table.from_columns(**inputs[i], workers=workers, cuda=args.cuda)
        )

    def update(i):
        base = models[1 - i]
        data = inputs[i]
        changed = (
            base.with_predictions(data["value"], data["priors"])
            if args.actor
            else base.with_values(data["value"])
        )
        return search_table(changed)

    def packed(i):
        model = Table.__new__(Table)
        model._table = NativeTable.from_columns(snapshots[i], workers, args.cuda)
        return search_table(model)

    def retained(i):
        return search_table(models[i])

    def snapshot(i):
        return _table_columns(inputs[i])

    def pack(i):
        return NativeTable.from_columns(snapshots[i], workers, None)

    if args.refresh or args.actor:
        changed = {"value", "priors"} if args.actor else {"value"}
        for name in inputs[0].keys() - changed:
            np.testing.assert_array_equal(inputs[0][name], inputs[1][name])
        print("prediction bytes", sum(inputs[0][key].nbytes for key in changed))
        calls = [rebuild, update, retained]
    else:
        calls = [rebuild, packed, retained]
    if compare_jax is not None:
        import jax

        params = [jax.block_until_ready(jax.device_put(x)) for x in inputs]
        ready = jax.block_until_ready(jax.device_put(ids))

        def jax_build(i):
            return compare_jax(inputs[i], ids)

        def jax_update(i):
            # Both engines start with the opposite snapshot and receive the same predictions and IDs.
            model = {**params[1 - i], **{k: inputs[i][k] for k in changed}}
            return compare_jax(model, ids)

        def jax_ready(i):
            return compare_jax(params[i], ready)

        calls.extend(
            [jax_build, jax_ready]
            if args.breakdown
            else [jax_build, jax_update, jax_ready]
        )
    if args.breakdown:
        calls.extend([snapshot, pack])
    samples = {fn: [] for fn in calls}
    for turn in range(-4, args.repeat):
        i = turn % 2
        for fn in calls:
            ms, result = milliseconds(partial(fn, i))
            if fn not in (snapshot, pack):
                check(expected[i], result, atol=TOLERANCE)
            elif fn is snapshot and result != snapshots[i]:
                raise AssertionError("model columns changed")
            del result
            if turn >= 0:
                samples[fn].append(ms)
        if turn % 2:
            calls.append(calls.pop(0))

    print("model bytes", sum(len(x) for x in snapshots[0] if x is not None))
    for fn, times in samples.items():
        median, tail = np.percentile(times, [50, 95])
        print(f"{fn.__name__} median {median:.4f} ms p95 {tail:.4f} ms", flush=True)


def jax_calls(ids, options):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search
    from device_oracle import predict, recurrent

    key = jax.random.key(0)

    @jax.jit
    def compiled(params, start, random_key):
        root = predict(params, start)
        return search(root, params, random_key, recurrent, **options)

    def fused(data, start):
        return jax.device_get(compiled(data, start, key))

    def reference(data):
        params = {name: jnp.asarray(x) for name, x in data.items()}
        root = predict(params, jnp.asarray(ids))
        report = search(root, params, key, recurrent, **options)
        return jax.device_get(report), None

    return reference, fused


def compare(width, budget, args):
    inputs = [task(args.rows, width, error)[0] for error in (0.0, 0.25)]
    if args.actor:
        # Permute unequal positive weights at every decision. Never change the probability of a chance outcome.
        for i, data in enumerate(inputs):
            order = (np.arange(args.rows)[:, None] + np.arange(3) + i) % 3
            data["priors"][: args.rows, :3] = np.array([1.0, 2.0, 4.0])[order]
    ids = np.arange(args.rows, dtype=np.int32)
    workers = args.workers if args.cuda is None else 1
    options = {"budget": budget, "candidates": 3}

    def native(data, rows):
        def build():
            columns = {k: v.tolist() for k, v in data.items()} if rows else data
            return Table.from_columns(**columns, workers=workers, cuda=args.cuda)

        cost, table = milliseconds(build)
        return table.search(ids, arrays=True, **options), cost

    # Include a full host report in each timing. Rotate after both inputs so each method sees both at every position. Keep model transfer and search asynchronous.
    compiled = None
    order = []
    if args.native_only:
        reference = partial(native, rows=True)
    else:
        reference, compiled = jax_calls(ids, options)
        order.extend(
            [
                ("JAX separate", reference),
                ("JAX compiled", lambda x: (compiled(x, ids), None)),
            ]
        )
    order.extend(
        [
            ("rows", partial(native, rows=True)),
            ("columns", partial(native, rows=False)),
        ]
    )
    total = {name: [] for name, _ in order}
    setup = {name: [] for name, _ in order}
    expected = [reference(data)[0] for data in inputs]
    if args.breakdown or args.refresh or args.actor:
        print(f"rows {args.rows} width {width} visits {budget}", flush=True)
        breakdown(inputs, ids, options, workers, compiled, expected, args)
        return
    for turn in range(-2, args.repeat):
        i = turn % 2
        for name, run in order:
            elapsed, (actual, build) = milliseconds(partial(run, inputs[i]))
            check(expected[i], actual, atol=TOLERANCE)
            if turn >= 0:
                total[name].append(elapsed)
                if build is not None:
                    setup[name].append(build)
        if turn % 2:
            order.append(order.pop(0))

    report = []
    for name, samples in total.items():
        ms = statistics.median(samples)
        msg = f"{name} {ms:.3f}"
        if setup[name]:
            msg += f" (build {statistics.median(setup[name]):.3f})"
        report.append(msg)
    print(
        f"rows {args.rows} width {width} visits {budget} median ms "
        + ", ".join(report),
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=int, default=1024)
    cli.add_argument("--budget", type=int, nargs="+", default=[6, 48])
    cli.add_argument("--repeat", type=int, default=16)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--cuda", type=int)
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="compare Rust representations without loading JAX",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--actor",
        action="store_true",
        help="refresh policy and value together on fixed dynamics",
    )
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="compare replacing only values with a full rebuild and a ready model",
    )
    mode.add_argument(
        "--breakdown",
        action="store_true",
        help="time preparation and model reuse separately",
    )
    args = cli.parse_args()
    if min(args.rows, args.repeat, args.workers, *args.budget) < 1:
        cli.error("use positive counts")
    if not args.native_only:
        import jax

        jax.config.update("jax_enable_x64", True)
        print("JAX", jax.__version__, jax.devices()[0], "rounds", args.repeat)
    else:
        print("Rust only, reference from Python rows, rounds", args.repeat)
    for width in (4, 16):
        for budget in args.budget:
            compare(width, budget, args)


if __name__ == "__main__":
    main()
