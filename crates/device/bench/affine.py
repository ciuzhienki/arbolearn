"""Compare f64 search on a continuous state space without repeated edges.

Use --native-only to check the Rust model against scalar NumPy formulas without JAX.
"""

import argparse

import numpy as np
from _timing import (
    compare_calls,
    milliseconds,
    planning_reference,
    rust_call,
    search_gate,
    search_matrix,
    selected_calls,
    single_tree,
)


def coefficients():
    # [x, t, 1] -> [(x + sign) / 2, t / 2, -sign * x].
    dynamics = [[[0.5, 0.0, -s], [0.0, 0.5, 0.0], [s * 0.5, 0.0, 0.0]] for s in (-1, 1)]
    head = [[0.25, -0.25, 0.0], [0.0, 0.0, 0.25], [0.0, 0.0, 0.0]]
    return tuple(map(np.asarray, (dynamics, [0.875, 0.875], head)))


def inputs(batch):
    # x lies strictly inside (-1, 1). The last action follows from its sign.
    # t identifies depth, so inverting the path also identifies the root.
    size = 1 << (batch - 1).bit_length()
    x = (2 * np.arange(batch) + 1) / size - 1.0
    return np.column_stack([x, np.ones(batch)])


def panel(batch, seed, *, shuffled):
    """Use the same stratified roots in ascending or shuffled order.

    Mirroring gives both actions equally many initial leads. An odd batch
    adds a tie at zero. A 24-bit grid keeps every state exact through 24
    transitions, even after a long run of one action.
    """
    grid = 1 << 24
    if type(batch) is not int or not 1 <= batch < 2 * grid:
        raise ValueError("expected a positive batch below 2**25")
    if type(seed) is not int or seed < 0 or type(shuffled) is not bool:
        raise ValueError("expected a nonnegative seed and a boolean shuffle flag")
    rng = np.random.default_rng(seed)
    half = batch // 2
    x = np.zeros(batch)
    if half:
        edges = 1 + np.arange(half + 1, dtype=np.int64) * (grid - 1) // half
        positive = rng.integers(edges[:-1], edges[1:]) / grid
        x[:half] = -positive[::-1]
        x[-half:] = positive
    if shuffled:
        rng.shuffle(x)
    return np.column_stack([x, np.ones(batch)])


def features(xp, state):
    return xp.concatenate((state, xp.ones_like(state[:, :1])), axis=1)


def prediction(xp, result, head, state):
    outputs = features(xp, state) @ head
    logits = outputs[:, :-1]
    return result(
        state,
        xp.zeros(len(state), dtype=xp.int32),
        outputs[:, -1:],
        xp.ones_like(logits, dtype=bool),
        xp.exp(logits - logits.max(1, keepdims=True)),
    )


def play(params, key, state, action):
    import jax.numpy as jnp
    from arbolearn_jax import Prediction, Transition

    del key
    weights, discounts, head = params
    out = jnp.einsum("bi,bij->bj", features(jnp, state), weights[action])
    child = prediction(jnp, Prediction, head, out[:, :-1])
    return Transition(child, out[:, -1:], discounts[action])


def scalar_step(xp, prediction_type, transition_type, state, action):
    """Evaluate the exact scalar formulas, with no matrix gathers."""
    x, t = state.T
    sign = 2 * action.astype(x.dtype) - 1
    y = 0.5 * (x + sign)
    next_state = xp.stack([y, 0.5 * t], axis=1)
    logits = xp.stack([0.25 * y, -0.25 * y], axis=1)
    child = prediction_type(
        next_state,
        xp.zeros_like(action, dtype=xp.int32),
        (0.125 * t)[:, None],
        xp.ones_like(logits, dtype=bool),
        xp.exp(logits - logits.max(1, keepdims=True)),
    )
    return transition_type(child, (-sign * x)[:, None], xp.full_like(x, 0.875))


def formula(params, key, state, action):
    """Also give XLA the scalar formulas."""
    import jax.numpy as jnp
    from arbolearn_jax import Prediction, Transition

    del params, key
    return scalar_step(jnp, Prediction, Transition, state, action)


def numpy_model(initial, weights, discounts, head):
    from arbolearn_native import ArrayPrediction, ArrayTransition, Recurrent

    def expand(batch):
        out = np.einsum("bi,bij->bj", features(np, batch.state), weights[batch.action])
        child = prediction(np, ArrayPrediction, head, out[:, :-1])
        return ArrayTransition(child, out[:, -1:], discounts[batch.action])

    return Recurrent.from_columns(
        prediction(np, ArrayPrediction, head, initial), expand
    )


def formula_model(initial, head):
    """Expand the scalar formulas in NumPy, independent of the transition matrices."""

    from arbolearn_native import ArrayPrediction, ArrayTransition, Recurrent

    def expand(batch):
        return scalar_step(
            np, ArrayPrediction, ArrayTransition, batch.state, batch.action
        )

    return Recurrent.from_columns(
        prediction(np, ArrayPrediction, head, initial), expand
    )


def jax_call(initial, params, options, *, step=play, single=False):
    """Prepare only the selected model representation before timing search."""
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import Prediction, search

    device = None if step is formula else jax.device_put(params)
    head = jax.device_put(params[-1]) if device is None else device[-1]
    root = prediction(jnp, Prediction, head, jnp.asarray(initial))
    if single:
        root, step = single_tree(root, step)
    key = jax.random.key(0)
    jax.block_until_ready((root, key, device))

    def compiled():
        return jax.device_get(search(root, device, key, step, **options))

    return compiled


def jax_calls(initial, params, options, *, single=False):
    return [
        ("JAX", jax_call(initial, params, options, single=single)),
        ("formula", jax_call(initial, params, options, step=formula, single=single)),
    ]


def compare(batch, budget, args, comparison=None):
    from arbolearn_native import Affine

    initial = inputs(batch)
    params = coefficients()
    roots = list(range(batch))
    options = {"budget": budget, "max_depth": 24}
    setup = 0.0
    calls = []
    models = []
    if args.native_only:
        # The first call is the reference for every other result.
        models.append(("NumPy formula", lambda: formula_model(initial, params[-1])))
    else:
        calls.extend(jax_calls(initial, params, options))
    models.append(("arrays", lambda: numpy_model(initial, *params)))
    models.append(("CPU", lambda: Affine(initial, *params)))
    if args.workers > 1:
        models.append(
            (
                f"CPU/{args.workers}",
                lambda: Affine(initial, *params, workers=args.workers),
            )
        )
    if args.cuda is not None:
        models.append(("CUDA", lambda: Affine(initial, *params, cuda=args.cuda)))
    for name, build in models:
        ms, model = milliseconds(build)
        setup += ms
        calls.append((name, rust_call(model, roots, options)))
        if args.native_only and name == "CPU":
            calls.append(("CPU lists", rust_call(model, roots, options, lists=True)))
    variants = {}
    if args.compare_precision:
        if not args.native_only:
            for name, run in jax_calls(initial, params, options, single=True):
                variants[f"{name} f32"] = run
        for precision in ("f32", "f32-compensated"):
            for engine, config in [
                ("CPU", {"workers": args.workers}),
                ("CUDA", {"cuda": args.cuda}),
            ]:
                if engine == "CUDA" and args.cuda is None:
                    continue
                model = Affine(initial, *params, tree_precision=precision, **config)
                label = f"{engine}/{args.workers}" if engine == "CPU" else engine
                variants[f"{label} {precision}"] = rust_call(model, roots, options)
    compare_calls(
        f"affine budget={budget}",
        selected_calls(calls, comparison),
        setup,
        args.repeat,
        comparison=comparison,
        atol=1e-12,
        spread=args.spread or comparison is not None,
        variants=variants,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, nargs="+", default=[1, 16, 128, 512, 2048])
    cli.add_argument("--budget", type=int, nargs="+", default=[8, 32, 128])
    cli.add_argument("--repeat", type=int, default=7)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--spread", action="store_true")
    cli.add_argument(
        "--compare-precision",
        action="store_true",
        help="measure f32 trees too and report changes against the double-precision reference",
    )
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="compare Rust with NumPy callbacks without loading JAX",
    )
    search_gate(cli, "CPU CPU/4")
    args = cli.parse_args()
    if min(*args.batch, args.repeat, args.workers) < 1 or min(args.budget) < 0:
        cli.error(
            "use positive batches, worker counts, repetitions and nonnegative budgets"
        )
    if max(args.batch) > 2**27:
        cli.error("use at most 2**27 roots to keep paths distinct at depth 24")
    if args.native_only:
        print("affine f64, Rust only, reference from NumPy formulas")
    with (
        search_matrix(cli, args, ("JAX", "formula")) as comparison,
        planning_reference(args),
    ):
        for batch in args.batch:
            for budget in args.budget:
                compare(batch, budget, args, comparison)


if __name__ == "__main__":
    main()
