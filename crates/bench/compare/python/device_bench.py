"""Time the optional device search and `mctx` on the same batch of Pgx positions.

usage: device_bench.py timing cpu|gpu <dir> [--batch B] [--budget N] [--repeat R]
                       [--rollout] [--memory] [--transform standardized|gumbel]
                       [--backend native --runner BIN [--workers N] [--two-passes] [--compact | --compare-slots]]

The native backend runs the Rust `othello` example of `arbolearn-device` and needs only the standard library.
"""

import argparse
import statistics
import subprocess
import sys
import time


def players(budget, rollout, transform):
    import mctx_bench as reference
    from arbolearn_jax import Prediction, Transition, search

    jax, jnp = reference.jax, reference.jnp

    def predict(state, key):
        # The playout gives a value for the mover. Keep fixed player coordinates through the entire tree.
        _, v = reference.leaf(state, key, rollout)
        first = jnp.where(state.current_player == 0, v, -v)
        values = jnp.stack([first, -first], axis=-1)
        legal = state.legal_action_mask & ~state.terminated[:, None]
        return Prediction(
            state,
            state.current_player,
            jnp.where(state.terminated[:, None], state.rewards, values),
            legal,
            legal.astype(jnp.float32),
        )

    def recurrent(params, key, state, action):
        del params
        state = jax.vmap(reference.ENV.step)(state, action)
        child = predict(state, key)
        return Transition(
            child, jnp.zeros_like(child.value), jnp.ones_like(child.value[:, 0])
        )

    @jax.jit
    def ours(state, key):
        k1, k2 = jax.random.split(key)
        root = predict(state, k1)
        return search(
            root, None, k2, recurrent, budget=budget, transform=transform
        ).action

    @jax.jit
    def mctx(state, key):
        return reference.search(state, key, budget, rollout)[0]

    return ours, mctx


def run_native(args):
    """Run the Rust benchmark, which validates its input and prints the results."""
    command = [args.runner, args.directory]
    for name in ("batch", "budget", "repeat", "transform"):
        command += [f"--{name}", str(getattr(args, name))]
    command += [
        f"--{name}" for name in ("rollout", "memory", "compact") if getattr(args, name)
    ]
    if args.compare_slots:
        command.append("--compare-slots")
    if args.two_passes:
        command.append("--two-passes")
    if args.device == "gpu":
        command += ["--cuda", "0"]
    if args.workers is not None:
        command += ["--workers", str(args.workers)]
    try:
        code = subprocess.run(command, check=False).returncode
    except OSError as error:
        print(f"cannot start the native runner, {error}", file=sys.stderr)
        return 1
    if code:
        print(f"{args.runner} failed with status {code}", file=sys.stderr)
    # A negative status names a signal, which shells report as 128 plus its number.
    return code if code >= 0 else 128 - code


def p95(samples):
    """Nearest rank, including when a run has fewer than twenty trials."""
    return sorted(samples)[-1 - len(samples) // 20]


def run_jax(parser, args):
    # Import the adapter before JAX so its "timing cpu|gpu" device choice takes effect.
    import common
    import mctx_bench as reference
    import numpy as np

    jax, jnp = reference.jax, reference.jnp
    if min(args.batch, args.budget, args.repeat) < 1:
        parser.error("batch, budget and repeat must be positive")
    device = jax.devices()[0]
    if device.platform != args.device:
        parser.error(f"requested {args.device}, got {device.platform}")
    positions = common.positions(args.directory, "midgames-40.json")
    unique = reference.states(positions[: args.batch])
    rows = jnp.arange(args.batch) % len(positions)
    roots = jax.tree.map(lambda x: x[rows], unique)
    if not jnp.all(roots.legal_action_mask.sum(-1) > 1):
        parser.error("all positions must require a decision")
    functions = players(args.budget, args.rollout, args.transform)
    legal = jax.device_get(roots.legal_action_mask)
    indices = np.arange(args.batch)
    samples = [[], []]
    to_host = [[], []]
    for i in range(args.repeat + 1):
        key = jax.random.PRNGKey(i).block_until_ready()
        # Warm both compilations, then alternate which search runs first.
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            start = time.perf_counter()
            actions = functions[k](roots, key).block_until_ready()
            seconds = time.perf_counter() - start
            # Stop the second clock after the same call returns actions to the host, as the Rust runner does.
            chosen = jax.device_get(actions)
            elapsed = time.perf_counter() - start
            if (
                chosen.shape != (args.batch,)
                or not np.issubdtype(chosen.dtype, np.integer)
                or not np.all((chosen >= 0) & (chosen < legal.shape[1]))
                or not np.all(legal[indices, chosen])
            ):
                raise RuntimeError("illegal move")
            if i:
                samples[k].append(seconds)
                to_host[k].append(elapsed)
    evaluator = "rollout" if args.rollout else "constant"
    print(
        f"{device.platform} ({device.device_kind}), JAX {jax.__version__}, "
        f"{args.batch} × {args.budget}, {evaluator}, {args.transform}"
    )
    for name, times, host, fn in zip(
        ("arbolearn_jax", "mctx"), samples, to_host, functions, strict=True
    ):
        median = statistics.median(times)
        print(
            f"{name} {args.batch * args.budget / median:,.0f} visits/s, "
            f"{1000 * median:,.2f} ms per batch"
        )
        print(f"{name} to host {1000 * statistics.median(host):,.2f} ms per batch")
        print(f"{name} P95 {1000 * p95(times):,.2f} ms per batch")
        print(f"{name} to host P95 {1000 * p95(host):,.2f} ms per batch")
        if args.memory:
            stats = fn.lower(roots, key).compile().memory_analysis()
            size = getattr(stats, "temp_size_in_bytes", None)
            if size is not None:
                print(f"{name} {size:,} temporary bytes (compiler estimate)")
            else:
                print(f"{name} temporary memory estimate unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["timing"])
    parser.add_argument("device", choices=["cpu", "gpu"])
    parser.add_argument("directory")
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--budget", type=int, default=800)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--rollout", action="store_true")
    parser.add_argument(
        "--transform", choices=["standardized", "gumbel"], default="standardized"
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="report native tree storage or JAX compiler estimates for temporaries",
    )
    parser.add_argument("--backend", choices=["jax", "native"], default="jax")
    parser.add_argument(
        "--two-passes",
        action="store_true",
        help="end after two passes even on a full board, native only",
    )
    slots = parser.add_mutually_exclusive_group()
    slots.add_argument(
        "--compare-slots",
        action="store_true",
        help="alternate the two layouts and check every action, native only",
    )
    slots.add_argument(
        "--compact",
        action="store_true",
        help="index moves by legal rank, native only",
    )
    parser.add_argument("--runner", help="path of the native runner")
    parser.add_argument("--workers", type=int, help="CPU threads of the native runner")
    args = parser.parse_args()
    if args.backend == "native":
        if not args.runner:
            parser.error("the native backend needs --runner")
        sys.exit(run_native(args))
    if args.compare_slots:
        parser.error("--compare-slots needs --backend native")
    if args.compact:
        parser.error("--compact needs --backend native")
    if args.two_passes:
        parser.error("--two-passes needs --backend native")
    if args.runner is not None or args.workers is not None:
        parser.error("--runner and --workers need --backend native")
    run_jax(parser, args)


if __name__ == "__main__":
    main()
