"""Prepare several policies on the same paired evidence, synchronizing all results."""

import argparse
from contextlib import nullcontext

import numpy as np
from _targets.oracle import check_reference, target
from _targets.timing import time_calls
from arbolearn_native import RootBatch

RULES = {
    "visits": {"use_visits": True},
    "greedy": {},
    "argmax": {"argmax": True},
    "epsilon": {"epsilon": 0.1},
    "boltzmann": {"temperature": 0.25},
    "elite": {"elite": 4},
}


def compare(rows, width, rules, args):
    rng = np.random.default_rng(20261221)
    q = rng.standard_normal((rows, width)).round(1)
    legal = rng.random(q.shape) > 0.2
    legal[:, :4] = True
    counts = rng.integers(1, 1000, size=q.shape, dtype=np.uint32)
    critic = rng.standard_normal(q.shape)
    host = q, legal, counts, critic
    batch = RootBatch(q, critic=critic, eligible=legal, counts=counts, cuda=args.cuda)
    options = [RULES[rule] for rule in rules]
    references = [target(rule, native_only=True)(*host) for rule in rules]
    for rule, reference in zip(rules, references, strict=True):
        check_reference(rule, host, reference)
    calls = [
        ("rust_many", lambda: batch.prepare_many(options, workers=args.workers)),
        (
            "rust_each",
            lambda: [batch.prepare(workers=args.workers, **opts) for opts in options],
        ),
    ]
    if not args.native_only:
        import jax

        inputs = jax.block_until_ready(jax.device_put(host))
        estimates = [target(rule) for rule in rules]

        def predict(*columns):
            return tuple(run(*columns) for run in estimates)

        grouped = jax.jit(predict)
        calls.extend(
            [
                ("jax_many", lambda: jax.block_until_ready(grouped(*inputs))),
                (
                    "jax_each",
                    lambda: tuple(
                        jax.block_until_ready(run(*inputs)) for run in estimates
                    ),
                ),
            ]
        )
    report = time_calls(
        calls,
        references,
        np.empty_like(q),
        args.repeat,
        spread=True,
        order_seed=args.order_seed,
        grouped=True,
    )
    print(f"rows={rows} actions={width} rules={','.join(rules)} {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", action="append", nargs=2, type=int, metavar=("ROOTS", "ACTIONS")
    )
    parser.add_argument("--rule", action="append", choices=tuple(RULES))
    parser.add_argument("--cuda", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--native-only", action="store_true", help="check against NumPy without JAX"
    )
    parser.add_argument("--repeat", type=int, default=31)
    parser.add_argument("--order-seed", type=int, default=20261222)
    args = parser.parse_args()
    shapes = args.shape or [(2048, 31), (4096, 64), (1024, 512)]
    if any(rows < 1 or width < 4 for rows, width in shapes):
        parser.error("each shape needs at least one root and four slots")
    if args.repeat < 1 or args.workers < 1 or args.order_seed < 0:
        parser.error("repeat and workers must be positive and order-seed nonnegative")
    if args.cuda is not None and (args.cuda < 0 or args.workers != 1):
        parser.error("choose a nonnegative CUDA device and one caller")
    context = nullcontext()
    if not args.native_only:
        import jax

        jax.config.update("jax_enable_x64", True)
        devices = jax.devices("gpu" if args.cuda is not None else "cpu")
        index = args.cuda or 0
        if index >= len(devices):
            parser.error("requested device unavailable")
        context = jax.default_device(devices[index])
        print(f"JAX {jax.__version__} on {devices[index]}", flush=True)
    print(
        f"workers={args.workers} repeats={args.repeat} order_seed={args.order_seed} units=ms",
        flush=True,
    )
    with context:
        for rows, width in shapes:
            compare(rows, width, args.rule or tuple(RULES), args)


if __name__ == "__main__":
    main()
