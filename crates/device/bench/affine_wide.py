"""Compare a wide affine model on CPU or CUDA against both JAX kernels."""

import argparse

import numpy as np
from _timing import (
    Comparisons,
    compare_calls,
    milliseconds,
    planning_reference,
    rust_call,
)
from affine import features, jax_call, prediction


def problem(batch, width, actions=4, *, seed=52441):
    """Use dyadic weights and keep the recurrent state bounded."""
    rng = np.random.default_rng(seed + width)
    n = width + 1
    initial = rng.integers(-128, 129, (batch, width)) / 128.0
    weights = rng.integers(-16, 17, (actions, n, n)) / (32 << width.bit_length())
    head = rng.integers(-16, 17, (n, actions + 1)) / 128.0
    discount = np.full(actions, 0.9375)
    return initial, (weights, discount, head)


def packed(params, key, state, action):
    """One matrix multiplication for all actions, then gather one output per row."""
    import jax.numpy as jnp
    from arbolearn_jax import Prediction, Transition

    del key
    weights, discounts, head = params
    all_outputs = features(jnp, state) @ weights
    outputs = all_outputs.reshape(len(state), len(discounts), -1)
    out = outputs[jnp.arange(len(state)), action]
    child = prediction(jnp, Prediction, head, out[:, :-1])
    return Transition(child, out[:, -1:], discounts[action])


def packed_params(params):
    weights, discounts, head = params
    matrix = weights.transpose(1, 0, 2).reshape(weights.shape[1], -1)
    return matrix, discounts, head


def references(initial, params, options):
    return [
        ("JAX", jax_call(initial, params, options)),
        ("JAX-packed", jax_call(initial, packed_params(params), options, step=packed)),
    ]


def benchmark(batch, width, args, summary):
    from arbolearn_native import Affine

    initial, params = problem(batch, width)
    roots = list(range(batch))
    options = {"budget": args.budget, "max_depth": 4}
    calls = [] if args.native_only else references(initial, params, options)
    setup = 0.0
    modes = ("thread", "warp")
    if args.cuda is None:
        modes = (
            ("inline", "batch", None)
            if args.schedule == "auto"
            else ("inline", "batch")
        )
    for mode in modes:
        elapsed, model = milliseconds(
            lambda schedule=mode: Affine(
                initial,
                *params,
                cuda=args.cuda,
                workers=args.workers,
                schedule=schedule,
            )
        )
        calls.append((mode or "auto", rust_call(model, roots, options)))
        setup += elapsed
    label = f"affine width={width} budget={args.budget}"
    compare_calls(
        label,
        calls,
        setup,
        args.repeat,
        atol=1e-12,
        spread=True,
        comparison=(summary, args.schedule, args.reference)
        if not args.native_only
        else None,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, default=1024)
    cli.add_argument(
        "--widths", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512]
    )
    cli.add_argument("--budget", type=int, default=16)
    cli.add_argument("--repeat", type=int, default=33)
    backend = cli.add_mutually_exclusive_group()
    backend.add_argument("--cuda", type=int, default=0)
    backend.add_argument("--cpu", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--native-only", action="store_true")
    cli.add_argument(
        "--schedule", choices=["thread", "warp", "inline", "batch", "auto"]
    )
    cli.add_argument(
        "--reference", choices=["both", "JAX", "JAX-packed"], default="both"
    )
    cli.add_argument("--require-no-slower", action="store_true")
    args = cli.parse_args()
    if min(args.batch, *args.widths, args.budget, args.repeat) < 1:
        cli.error("expected positive dimensions, budget and repeat count")
    if args.native_only and args.require_no_slower:
        cli.error("a JAX comparison requires a reference")
    if args.cpu:
        if args.schedule in ("thread", "warp"):
            cli.error("--cpu supports auto, inline or batch")
        args.cuda = None
        args.schedule = args.schedule or "auto"
        print(f"CPU workers={args.workers}")
    else:
        if args.schedule in ("inline", "batch", "auto"):
            cli.error("CUDA supports thread or warp")
        args.schedule = args.schedule or "warp"
    if args.workers < 1 or (args.cuda is not None and args.workers != 1):
        cli.error("use positive workers on CPU and one on CUDA")
    args.reference = (
        ("JAX", "JAX-packed") if args.reference == "both" else (args.reference,)
    )
    summary = Comparisons()
    with planning_reference(args):
        for width in args.widths:
            benchmark(args.batch, width, args, summary)
    summary.report()
    if args.require_no_slower:
        failures = summary.regressions(
            {(args.schedule, name): len(args.widths) for name in args.reference}
        )
        if failures:
            raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
