"""Compare planners on distinct roots of the same discounted control problem.

Run from the checkout with PYTHONPATH=research/jax:examples/accelerator:crates/bench/compare/python.
All decisions are legal. Value iteration scores the chosen actions independently.
"""

import argparse
import os
import random
import statistics
from contextlib import nullcontext
from importlib.metadata import version

import numpy as np
from _timing import Comparisons, balanced, check, milliseconds, p95, rust_call
from arbolearn_native import Table


def task(width, states=1024):
    """Uniform priors and a deliberately short initial estimate. Cycles are allowed."""
    rng = random.Random(123 + width)
    shape = (states, width)
    successors = [rng.randrange(states) for _ in range(states * width)]
    rewards = [rng.uniform(-1.0, 1.0) for _ in range(states * width)]
    next_id = np.asarray(successors, dtype=np.int32).reshape(shape)
    reward = np.asarray(rewards).reshape(shape)
    discount = np.full(shape, 0.8)
    value = np.max(reward, axis=1)
    estimate = value.copy()
    for _ in range(256):
        q = reward + discount * estimate[next_id]
        better = np.max(q, axis=1)
        if np.max(np.abs(estimate - better)) < 1e-12:
            break
        estimate = better
    else:
        raise RuntimeError("reference did not converge")
    return {
        "child": next_id,
        "reward": reward[..., None],
        "discount": discount,
        "value": value[:, None],
        "priors": np.ones(shape),
        "legal": np.ones(shape, dtype=bool),
        "player": np.zeros(states, dtype=np.int32),
    }, q


def implementations(params, ids, budget, depth, options):
    import jax
    import jax.numpy as jnp
    import mctx
    from arbolearn_jax import Result, search
    from device_oracle import predict, recurrent

    def logits(prior):
        return jnp.log(prior) if options["reconsider"] else jnp.zeros_like(prior)

    def step(params, key, action, state):
        del key
        child = params["child"][state, action]
        return mctx.RecurrentFnOutput(
            reward=params["reward"][state, action, 0],
            discount=params["discount"][state, action],
            prior_logits=logits(params["priors"][child]),
            value=params["value"][child, 0],
        ), child

    table, states = jax.device_put((params, np.asarray(ids, dtype=np.int32)))
    root = predict(table, states)
    key = jax.random.key(0)
    baseline = mctx.RootFnOutput(
        prior_logits=logits(root.priors),
        value=root.value[:, 0],
        embedding=states,
    )
    jax.block_until_ready((table, root, key, baseline))

    @jax.jit
    def reference(data, inputs, random_key):
        output = mctx.gumbel_muzero_policy(
            params=data,
            rng_key=random_key,
            root=inputs,
            recurrent_fn=step,
            num_simulations=budget,
            max_depth=depth,
            gumbel_scale=0.0,
            max_num_considered_actions=16,
        )
        summary = output.search_tree.summary()
        policy = output.action_weights
        return Result(
            output.action,
            summary.visit_counts,
            summary.value[:, None],
            policy,
            (policy * summary.qvalues).sum(-1, keepdims=True),
            summary.qvalues[..., None],
        )

    def ours():
        return jax.device_get(search(root, table, key, recurrent, **options))

    def theirs():
        return jax.device_get(reference(table, baseline, key))

    return ours, theirs


def verify(result, rows, width, budget):
    if result.action.shape != (rows,) or np.any(
        (result.action < 0) | (result.action >= width)
    ):
        raise ValueError("invalid moves")
    if any(not np.all(np.isfinite(x)) for x in result):
        raise ValueError("nonfinite root statistics")
    np.testing.assert_array_equal(result.visits.sum(-1), np.full(rows, budget))
    np.testing.assert_allclose(result.improved.sum(-1), 1, atol=2e-6, rtol=0)


def compare(args, summary, rows, width, budget, depth=None):
    data, q = task(width)
    ids = list(range(rows))
    options = {
        "budget": budget,
        "transform": "gumbel",
        "max_depth": depth,
        "reconsider": args.reconsider,
    }
    if args.reconsider:
        rng = np.random.default_rng(2851 + width)
        data["priors"] = np.exp(rng.normal(size=data["priors"].shape))
    rust = Table.from_columns(**data, cuda=args.cuda)
    calls = [("Rust", rust_call(rust, ids, options))]
    if args.reconsider:
        fixed = dict(options, reconsider=False)
        calls.append(("Rust fixed", rust_call(rust, ids, fixed)))
    if args.lists:
        calls.append(("Rust lists", rust_call(rust, ids, options, lists=True)))
    if args.workers > 1:
        pool = Table.from_columns(**data, workers=args.workers)
        calls.append((f"Rust x{args.workers}", rust_call(pool, ids, options)))
    if not args.native_only:
        host, external = implementations(data, ids, budget, depth, options)
        calls.extend([("JAX", host), ("Mctx", external)])
    frozen = {}
    timings = {name: [] for name, _ in calls}
    print(f"{rows} roots, {width} actions, {budget} visits, depth {depth}", flush=True)
    for name, run in calls:
        first, result = milliseconds(run)
        verify(result, rows, width, budget)
        frozen[name] = result
        if name not in ("Mctx", "Rust fixed"):
            check(frozen["Rust"], result)
        if name == "Mctx" and args.reconsider:
            matched = frozen["Rust"]
            np.testing.assert_array_equal(matched.action, result.action)
            np.testing.assert_array_equal(matched.visits, result.visits)
            visited = matched.visits > 0
            for a, b in (
                (matched.value, result.value),
                (matched.improved, result.improved),
                (matched.qvalues[visited], result.qvalues[visited]),
            ):
                np.testing.assert_allclose(a, b, rtol=0, atol=2e-6, equal_nan=False)
        regret = q[ids].max(-1) - q[ids, result.action]
        different = np.count_nonzero(result.action != frozen["Rust"].action)
        print(
            f"{name}, first {first:.3f} ms, best {np.mean(regret == 0):.4%}, mean regret {regret.mean():.6f}, moves differing {different}",
            flush=True,
        )
    for i in range(1, args.repeat + 1):
        for name, run in balanced(calls, i):
            elapsed, result = milliseconds(run)
            timings[name].append(elapsed)
            check(frozen[name], result)
    times = {}
    for name, values in timings.items():
        times[name] = statistics.median(values)
        times["p95_" + name] = p95(values)
        print(
            f"{name}, median {times[name]:.4f} ms, p95 {times['p95_' + name]:.4f} ms, "
            f"range {min(values):.4f} to {max(values):.4f}",
            flush=True,
        )
    for pair in references(args):
        summary.record(times, *pair)


def references(args):
    # Mctx uses a different elimination schedule unless --reconsider is set.
    if args.native_only:
        return []
    left = f"Rust x{args.workers}" if args.workers > 1 else "Rust"
    peers = ["JAX", "Mctx"] if args.reconsider else ["JAX"]
    return [(left, peer) for peer in peers]


def shapes(args):
    if args.reconsider:
        cases = [
            (512, 3, 5),
            (256, 5, 12),
            (256, 8, 64),
            (256, 15, 50),
            (256, 8, 65, 1),
        ]
    else:
        cases = [
            (32, 2, 32),
            (1024, 2, 128),
            (256, 8, 64),
            (256, 32, 64),
            (1024, 8, 64, 1),
        ]
    return cases[:1] if args.quick else cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--repeat", type=int, default=7)
    cli.add_argument("--quick", action="store_true")
    cli.add_argument(
        "--lists", action="store_true", help="also convert nested lists to arrays"
    )
    cli.add_argument("--native-only", action="store_true")
    cli.add_argument(
        "--reconsider",
        action="store_true",
        help="use unequal priors and check the visit-count schedule against Mctx",
    )
    cli.add_argument(
        "--require-no-slower",
        action="store_true",
        help="check array results with the selected worker count against each matching search at median and p95",
    )
    args = cli.parse_args()
    if args.require_no_slower and args.native_only:
        cli.error("--require-no-slower needs JAX")
    if (
        args.workers < 1
        or args.repeat < 1
        or (args.cuda is not None and args.workers != 1)
    ):
        cli.error("use positive counts and one worker for CUDA")
    context = nullcontext()
    description = "Rust on CPU" if args.cuda is None else f"Rust on CUDA {args.cuda}"
    if not args.native_only:
        import jax

        jax.config.update("jax_enable_x64", True)
        device = jax.devices("cpu" if args.cuda is None else "gpu")[args.cuda or 0]
        description = (
            f"JAX {jax.__version__}, Mctx {version('mctx')}, {device.device_kind}"
        )
        context = jax.default_device(device)
    cores = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    print(f"{description}, {cores} visible CPUs, median of {args.repeat}")
    summary = Comparisons()
    cases = shapes(args)
    with context:
        for case in cases:
            compare(args, summary, *case)
    summary.report()
    expected = dict.fromkeys(references(args), len(cases))
    if args.require_no_slower and (issues := summary.regressions(expected)):
        cli.error("\n".join(issues))


if __name__ == "__main__":
    main()
