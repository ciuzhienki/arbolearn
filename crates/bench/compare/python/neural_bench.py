"""Time decisions and score moves with a shared, fitted Othello network.

The default compares JAX and Mctx. Pass --backend native --runner BIN to fit with Burn and run MCTS in Rust. Only the Python standard library is needed for that path.
"""

import argparse
import math
import statistics
import subprocess
import time
from pathlib import Path


def evaluate(params, state):
    import othello_net as net

    return net.predict(params, state.observation, state.legal_action_mask)


def prediction(params, state):
    import jax.numpy as jnp
    from arbolearn_jax import Prediction

    logits, v = evaluate(params, state)
    first = jnp.where(state.current_player == 0, v, -v)
    values = jnp.stack([first, -first], axis=-1)
    return Prediction.from_logits(
        state,
        state.current_player,
        jnp.where(state.terminated[:, None], state.rewards, values),
        state.legal_action_mask & ~state.terminated[:, None],
        logits,
    )


def recurrent(params, key, state, action):
    import jax.numpy as jnp
    import othello_net as net
    from arbolearn_jax import Transition

    del key
    child = prediction(params, net.STEP(state, action))
    return Transition(
        child, jnp.zeros_like(child.value), jnp.ones_like(child.value[:, 0])
    )


def mctx_recurrent(params, key, action, state):
    import jax.numpy as jnp
    import mctx
    import othello_net as net

    del key
    mover = state.current_player
    child = net.STEP(state, action)
    logits, value = evaluate(params, child)
    # `mctx` uses mover-relative coordinates. In Pgx Othello even a pass changes sides.
    return mctx.RecurrentFnOutput(
        reward=child.rewards[jnp.arange(action.size), mover],
        discount=jnp.where(child.terminated, 0.0, -1.0),
        prior_logits=logits,
        value=jnp.where(child.terminated, 0.0, value),
    ), child


def players(
    budget,
    max_depth,
    baseline=None,
    *,
    qtransform=None,
):
    import jax
    import mctx

    # Initialize the environment before tracing its step function.
    import othello_net  # noqa: F401
    from arbolearn_jax import search

    if qtransform is None:
        qtransform = mctx.qtransform_completed_by_mix_value

    def with_search(implementation):
        @jax.jit
        def play(params, state, key):
            root = prediction(params, state)
            return implementation(
                root, params, key, recurrent, budget=budget, max_depth=max_depth
            ).action

        return play

    @jax.jit
    def reference(params, state, key):
        logits, value = evaluate(params, state)
        return mctx.gumbel_muzero_policy(
            params=params,
            rng_key=key,
            root=mctx.RootFnOutput(prior_logits=logits, value=value, embedding=state),
            recurrent_fn=mctx_recurrent,
            num_simulations=budget,
            max_depth=max_depth,
            invalid_actions=~state.legal_action_mask,
            max_num_considered_actions=16,
            gumbel_scale=0.0,
            qtransform=qtransform,
        ).action

    return with_search(search), reference if baseline is None else with_search(baseline)


def check_moves(names, selected, legal, *, paired):
    """Check every timed call, including calls after warm-up on the same positions."""
    import numpy as np

    rows = np.arange(len(legal))
    for name, actions in zip(names, selected, strict=True):
        if (
            not np.all((actions >= 0) & (actions < legal.shape[1]))
            or not legal[rows, actions].all()
        ):
            raise RuntimeError(f"{name} played an illegal move")
        if not np.all(actions == actions[0]):
            raise RuntimeError(f"{name} returned inconsistent moves on repeated inputs")
    if paired:
        changed = np.count_nonzero(selected[0][0] != selected[1][0])
        if changed:
            raise RuntimeError(
                f"paired searches disagree on {changed} of {len(rows)} moves"
            )


def measure(params, states, best, batch, budget, repeat, max_depth, baseline=None):
    import jax
    import numpy as np

    count = len(best)
    if count % batch:
        raise ValueError("batch must divide the number of test positions")
    batches = [
        jax.tree.map(lambda x, start=i: x[start : start + batch], states)
        for i in range(0, count, batch)
    ]
    jax.block_until_ready((params, batches))
    legal = np.asarray(states.legal_action_mask)
    best = np.asarray(best)
    funcs = players(budget, max_depth, baseline)
    names = ("arbolearn_jax", "mctx" if baseline is None else "original_jax")
    key = jax.random.key(0)
    compiled = [fn.lower(params, batches[0], key).compile() for fn in funcs]
    for fn in compiled:
        fn(params, batches[0], key).block_until_ready()
    samples = [[], []]
    selected = [[], []]
    for i in range(repeat * len(batches)):
        state = batches[i % len(batches)]
        key = jax.random.key(i + 1).block_until_ready()
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            start = time.perf_counter()
            actions = compiled[k](params, state, key).block_until_ready()
            samples[k].append(time.perf_counter() - start)
            selected[k].append(np.asarray(actions))

    choices = [np.concatenate(output).reshape(repeat, count) for output in selected]
    check_moves(names, choices, legal, paired=baseline is not None)
    rows = np.arange(count)
    for name, fn, times, actions in zip(names, compiled, samples, choices, strict=True):
        hits = int(best[rows, actions[0]].sum())
        tail = sorted(times)[math.ceil(0.95 * len(times)) - 1]
        temp = getattr(fn.memory_analysis(), "temp_size_in_bytes", None)
        print(
            f"{name} batch={batch} budget={budget} samples={len(times)} "
            f"decisions/s={count * repeat / sum(times):.2f} "
            f"p50_ms={statistics.median(times) * 1000:.2f} p95_ms={tail * 1000:.2f} "
            f"optimal={hits}/{count} temp_bytes={temp}",
            flush=True,
        )


def check_split(train, test):
    import numpy as np

    train_keys = set(map(bytes, np.asarray(train)))
    if not train_keys.isdisjoint(map(bytes, np.asarray(test))):
        raise ValueError("train and test positions overlap")


def distill(teacher, train, test, train_scores, test_scores, args, depth):
    """One supervised round with the same teacher, optimizer, and child labels."""
    import jax
    import numpy as np
    import othello_net as net
    from arbolearn_jax import search

    budget = args.budget
    legal = np.asarray(train.legal_action_mask)
    labels = np.asarray(test_scores)
    rows = np.arange(len(labels))
    best = labels.max(-1)
    play, _ = players(budget, depth)
    key = jax.random.key(0)
    reference = {}

    def score(name, params):
        logits, _ = evaluate(params, test)
        for mode, actions in [
            ("network", logits.argmax(-1)),
            ("search", play(params, test, key)),
        ]:
            a = np.asarray(actions)
            if np.any((a < 0) | (a >= net.SLOTS)) or np.any(labels[rows, a] == -2):
                raise RuntimeError("illegal held-out move")
            regret = best - labels[rows, a]
            hit = regret == 0
            baseline = reference.setdefault(mode, hit)
            print(
                f"{name} {mode} optimal={hit.sum()}/{len(hit)} regret={regret.mean():.5f} "
                f"vs_teacher=+{(hit & ~baseline).sum()}/-{(~hit & baseline).sum()}",
                flush=True,
            )

    score("teacher", teacher)
    for transform in ("standardized", "gumbel"):
        # Same Gumbel draws, once per training root, for both transforms.
        result = search(
            prediction(teacher, train),
            teacher,
            jax.random.key(2026),
            recurrent,
            budget=budget,
            max_depth=depth,
            transform=transform,
            gumbel_scale=1.0,
        )
        np.testing.assert_array_equal(np.asarray(result.visits).sum(-1), budget)
        for target, policy in [
            ("improved", result.improved),
            ("visits", result.visits / budget),
        ]:
            weights = np.asarray(policy)
            np.testing.assert_allclose(weights.sum(-1), 1.0, atol=1e-5)
            if np.any(weights < 0) or np.any(weights[~legal]):
                raise RuntimeError("invalid policy label")
            # Hold the teacher, targets, mini-batches and evaluation roots fixed.
            for seed in range(2026, 2031):
                student = net.fit(
                    net.initialize(args.width, args.blocks, seed),
                    train,
                    policy,
                    train_scores,
                    args.epochs,
                    args.value_source,
                )
                score(f"{transform}-{target} seed={seed}", student)


def dataset_options(cli):
    cli.add_argument("device", choices=["cpu", "gpu"])
    cli.add_argument("directory")
    cli.add_argument("--batches", type=int, nargs="+", default=[32, 128, 256])
    cli.add_argument("--holdout", type=int, default=256)
    cli.add_argument("--repeat", type=int, default=3)
    cli.add_argument("--width", type=int, default=64)
    cli.add_argument("--blocks", type=int, default=2)
    cli.add_argument("--epochs", type=int, default=6)
    cli.add_argument(
        "--value-source", choices=["children", "roots"], default="children"
    )


def check_options(cli, args):
    if (
        min(
            args.holdout,
            args.budget,
            args.repeat,
            args.width,
            args.blocks,
            args.epochs,
            *args.batches,
        )
        < 1
    ):
        cli.error("all counts must be positive")
    if any(args.holdout % b for b in args.batches):
        cli.error("each batch size must divide holdout")


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    dataset_options(cli)
    cli.add_argument("--budget", type=int, default=128)
    cli.add_argument(
        "--deep-budget",
        type=int,
        default=0,
        help="also time this budget at the largest batch size",
    )
    cli.add_argument(
        "--max-depth",
        type=int,
        action="append",
        help="cap both searches, 0 for unrestricted. Repeat to reuse the fitted network",
    )
    cli.add_argument(
        "--paired",
        action="store_true",
        help="time against original_jax on PYTHONPATH and check every chosen move",
    )
    cli.add_argument(
        "--distill",
        action="store_true",
        help="compare four search targets with five matched initializations each",
    )
    cli.add_argument("--backend", choices=["jax", "native"], default="jax")
    cli.add_argument("--runner", help="path to the arbolearn-burn othello example")
    args = cli.parse_args(argv)
    if args.backend == "native":
        if not args.runner:
            cli.error("the native backend needs --runner")
        if args.paired:
            cli.error("--paired compares two JAX implementations")
    elif args.runner is not None:
        cli.error("--runner needs --backend native")
    args.max_depth = args.max_depth or [0]
    check_options(cli, args)
    if args.deep_budget < 0 or min(args.max_depth) < 0:
        cli.error("deep budget and depth limit must be nonnegative")
    return args


def fit_network(args):
    """Train once and share the same split, network, and solved labels with either runner."""
    import common
    import jax
    import numpy as np
    import othello_net as net

    if args.device == "cpu":
        jax.config.update("jax_platforms", "cpu")
    device = jax.devices()[0]
    if device.platform != args.device:
        raise SystemExit(f"requested {args.device}, got {device.platform}")
    positions = common.positions(args.directory, "endgames-14.json")
    split = len(positions) - args.holdout
    if split < 32:
        raise SystemExit("need at least 32 training positions in addition to holdout")
    states, best, scores = net.dataset(positions)
    train = jax.tree.map(lambda x: x[:split], states)
    test = jax.tree.map(lambda x: x[split:], states)
    check_split(train.observation, test.observation)
    print(
        f"{device.device_kind} JAX {jax.__version__}, width={args.width} blocks={args.blocks}, "
        f"epochs={args.epochs} train={split} holdout={args.holdout}",
        flush=True,
    )
    params = net.fit(
        net.initialize(args.width, args.blocks),
        train,
        best[:split],
        scores[:split],
        args.epochs,
        args.value_source,
    )
    logits, _ = evaluate(params, test)
    greedy = np.asarray(logits.argmax(-1))
    targets = np.asarray(best[split:])
    print(
        f"network alone: optimal={targets[np.arange(args.holdout), greedy].sum()}/{args.holdout}",
        flush=True,
    )
    return params, train, test, targets, scores[:split], scores[split:]


def run_native(args):
    """Fit and search inside one Rust process without exporting a training record."""

    def csv(items):
        return ",".join(map(str, items))

    command = [
        args.runner,
        "--fit-search",
        args.device,
        str(Path(args.directory) / "endgames-14.json"),
        str(args.holdout),
        str(args.width),
        str(args.blocks),
        str(args.epochs),
        args.value_source,
        *(["--distill"] if args.distill else []),
        "--batches",
        csv(args.batches),
        "--budgets",
        str(args.budget),
        "--depths",
        csv(args.max_depth),
        "--repeat",
        str(args.repeat),
    ]
    if args.deep_budget:
        command.extend(("--deep-budget", str(args.deep_budget)))
    try:
        code = subprocess.run(command, check=False).returncode
    except OSError as error:
        raise SystemExit(f"cannot start the native runner, {error}") from error
    if code:
        raise SystemExit(code if code > 0 else 128 - code)


def main():
    args = parse_args()
    if args.backend == "native":
        return run_native(args)
    baseline = None
    if args.paired:
        try:
            from original_jax import search as baseline
        except ModuleNotFoundError as exc:
            if exc.name != "original_jax":
                raise
            raise SystemExit(
                "--paired needs a second package named original_jax on PYTHONPATH"
            ) from exc
    params, train, test, targets, train_scores, test_scores = fit_network(args)
    workloads = [(batch, args.budget) for batch in args.batches]
    if args.deep_budget:
        workloads.append((max(args.batches), args.deep_budget))
    for limit in args.max_depth:
        depth = limit or None
        print(f"depth={depth or 'unrestricted'}", flush=True)
        if args.distill:
            distill(params, train, test, train_scores, test_scores, args, depth)
        for batch, budget in workloads:
            measure(params, test, targets, batch, budget, args.repeat, depth, baseline)


if __name__ == "__main__":
    main()
