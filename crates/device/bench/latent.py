"""Compare full recurrent planning on identical encoded histories.

Use PYTHONPATH=research/jax from the repository with the native Rust wheel installed.
Optional --weights accepts JSON from the Burn latent example with --export.
Use --native-only to check Rust against a NumPy model and a separate run with the projection cache disabled. This needs neither JAX nor arbolearn_jax.
"""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from _timing import (
    Comparisons,
    check,
    compare_calls,
    milliseconds,
    planning_reference,
    rust_call,
    single_tree,
)
from arbolearn_native import ArrayPrediction, ArrayTransition, Latent, Recurrent


def generate(hidden, batch, actions=4):
    # Scale every hidden-to-hidden row by the inverse square root of fan-in.
    rng = np.random.default_rng(3821)
    f, a = 5, actions
    layers = [
        (hidden + f + a + 1, 2 * hidden),
        (hidden + a, hidden),
        (hidden, 3 * a + 1),
    ]
    data = np.concatenate(
        [rng.normal(0, 1 / np.sqrt(n), (n + 1) * m) for n, m in layers]
    )
    weights = {
        "features": f,
        "hidden": hidden,
        "actions": a,
        "gated": True,
        "data": data.astype(np.float32),
    }
    rows = [
        {
            "initial": rng.normal(size=f),
            "history": [(i % a, 0.0, rng.normal(size=f))],
            "actions": list(range(a)),
        }
        for i in range(batch)
    ]
    return weights, rows


def cues(batch):
    return [
        {
            "initial": [1.0 if i % 2 else -1.0, 0.0, 0.0],
            "history": [(0, 0, [0, 1, 0])] * (1 + (i // 2) % 31) + [(0, 0, [0, 0, 1])],
            "actions": [1, 2],
        }
        for i in range(batch)
    ]


def recurrent(params, key, parent, action):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import Prediction, Transition

    del key
    gamma, dynamics, head = params[:3]
    h = parent.shape[1]
    a = dynamics.shape[0] - 1 - h
    # Parent rewards and continuation logits belong to the selected action.
    outcomes = parent @ head[:-1, a + 1 :] + head[-1, a + 1 :]
    batch = jnp.arange(len(action))
    reward = outcomes[batch, action]
    discount = gamma * jax.nn.sigmoid(outcomes[batch, a + action])
    child = jnp.tanh(parent @ dynamics[:h] + dynamics[-1] + dynamics[h + action])
    scores = child @ head[:-1, : a + 1] + head[-1, : a + 1]
    logits = scores[:, :a]
    prediction = Prediction.from_logits(
        child,
        jnp.zeros_like(action),
        scores[:, a:],
        jnp.ones_like(logits, dtype=bool),
        logits,
    )
    if len(params) == 4:
        decay = params[3]
        reward = reward + (discount * (1 - decay)) * scores[:, a]
        discount = discount * decay
    return Transition(prediction, reward[:, None], discount)


def grouped_predictions(group):
    import jax

    # Hold the tree batch and visit schedule fixed. Only the recurrent neural calculation sees smaller matrices. The predictor ignores its random key.
    def predict(params, key, parent, action):
        inputs = parent.reshape(-1, group, parent.shape[1]), action.reshape(-1, group)
        outputs = jax.lax.map(lambda pair: recurrent(params, key, *pair), inputs)
        return jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), outputs)

    return predict


def unpack(weights, rows):
    """Compare recurrent implementations from identical float32 states and legal priors."""
    hidden, values, probabilities = zip(
        *Latent.predict(rows, weights=weights), strict=True
    )
    h, a = weights["hidden"], weights["actions"]
    head_size = (h + 1) * (3 * a + 1)
    data = np.asarray(weights["data"], np.float32).astype(np.float64)
    head = data[-head_size:].reshape(h + 1, -1)
    dynamics = data[:-head_size][-(h + a + 1) * h :].reshape(-1, h)
    legal = np.zeros((len(rows), a), bool)
    priors = np.zeros((len(rows), a), np.float64)
    for i, (row, p) in enumerate(zip(rows, probabilities, strict=True)):
        legal[i, row["actions"]] = True
        priors[i, row["actions"]] = p
    roots = ArrayPrediction(
        np.asarray(hidden, np.float64),
        np.zeros(len(rows), np.int32),
        np.asarray(values, np.float64)[:, None],
        legal,
        priors,
    )
    encoder = data[: -head_size - dynamics.size].reshape(
        h + weights["features"] + a + 2, -1
    )
    return roots, encoder, dynamics, head


def check_encoder(rows, roots, encoder, head):
    """Independently replay real observations, including the optional carry gate."""
    h = roots.state.shape[1]
    a = roots.legal.shape[1]
    encoder, head = encoder.astype(np.float32), head.astype(np.float32)
    for index, row in enumerate(rows):
        hidden = np.zeros(h, np.float32)
        for action, reward, features in [
            (None, 0, row["initial"]),
            *row.get("history", ()),
        ]:
            one_hot = np.zeros(a, np.float32)
            if action is not None:
                one_hot[action] = 1
            inputs = np.array([*hidden, *features, *one_hot, reward], np.float32)
            outputs = inputs @ encoder[:-1] + encoder[-1]
            proposal = np.tanh(outputs[:h])
            if outputs.size == h:
                hidden = proposal
            else:
                with np.errstate(over="ignore"):
                    gate = 1 / (1 + np.exp(1 - outputs[h:]))
                hidden = hidden + gate * (proposal - hidden)
        np.testing.assert_allclose(hidden, roots.state[index], rtol=0, atol=2e-6)
        scores = hidden @ head[:-1] + head[-1]
        np.testing.assert_allclose(scores[a], roots.value[index, 0], rtol=0, atol=2e-6)
        slots = list(row["actions"])
        logits = scores[slots]
        p = np.exp(logits - logits.max())
        np.testing.assert_allclose(
            p / p.sum(), roots.priors[index, slots], rtol=0, atol=2e-6
        )


def numpy_model(weights, rows, gamma, decay, *, batch_limit=None):
    """Keep the same Rust trees, replacing every transition and subsequent prediction."""
    roots, encoder, dynamics, head = unpack(weights, rows)
    check_encoder(rows, roots, encoder, head)
    h, a = weights["hidden"], weights["actions"]

    def expand(batch):
        state, action = batch.state, batch.action
        # Read the edge outputs at the parent. The child value is the bootstrap for this edge.
        outputs = state @ head[:-1] + head[-1]
        row = np.arange(len(action))
        reward = outputs[row, a + 1 + action]
        with np.errstate(over="ignore"):
            discount = gamma / (1 + np.exp(-outputs[row, 2 * a + 1 + action]))
        child = np.tanh(state @ dynamics[:h] + dynamics[h + action] + dynamics[-1])
        scores = child @ head[:-1] + head[-1]
        logits = scores[:, :a]
        value = scores[:, a : a + 1]
        prediction = ArrayPrediction.from_logits(
            child,
            np.zeros_like(action),
            value,
            np.ones_like(logits, dtype=bool),
            logits,
        )
        return ArrayTransition(
            prediction,
            reward[:, None] + (discount[:, None] * (1 - decay)) * value,
            discount * decay,
        )

    return Recurrent.from_columns(roots, expand, batch_limit=batch_limit)


def reference(weights, rows, gamma, options, decay, group=None, *, single=False):
    import jax
    from arbolearn_jax import Prediction, search

    initial, _, dynamics, head = unpack(weights, rows)
    roots = Prediction(*jax.device_put(initial[:5]))
    params = (np.float64(gamma), dynamics, head)
    if decay != 1:
        params += (np.float64(decay),)
    params = jax.device_put(params)
    key = jax.random.key(0)
    predict = recurrent if group is None else grouped_predictions(group)
    if single:
        roots, predict = single_tree(roots, predict)
    if "row_budgets" in options:
        options = dict(
            options,
            row_budgets=jax.device_put(np.asarray(options["row_budgets"], np.int32)),
        )
        jax.block_until_ready(options["row_budgets"])
    jax.block_until_ready((roots, params, key))

    def run():
        return jax.device_get(search(roots, params, key, predict, **options))

    return run


def compare(args, weights, rows, *, cue=False, comparison=None):
    gamma = 1.0 if cue else 0.95
    depth = 1 if cue else args.depth
    options = {"budget": args.budget, "max_depth": depth}
    if args.candidates is not None:
        options["candidates"] = args.candidates
    if args.row_budgets:
        pattern = args.row_budgets
        options["row_budgets"] = [pattern[i % len(pattern)] for i in range(len(rows))]
    reference_calls = []
    variants = {}
    limits = args.compare_cache
    if args.native_only:
        # Keep the independent check outside the timed region and bound the callback workload on wide models.
        subset = rows[:32]
        indices = list(range(len(subset)))
        oracle = numpy_model(weights, subset, gamma, args.trace_decay)
        subset_options = options.copy()
        if args.row_budgets:
            subset_options["row_budgets"] = options["row_budgets"][: len(indices)]
        expected = oracle.search(indices, arrays=True, **subset_options)
        native = Latent(subset, weights=weights, gamma=gamma, cuda=args.cuda)
        actual = native.search(
            indices, arrays=True, trace_decay=args.trace_decay, **subset_options
        )
        check(expected, actual)
        limits = dict.fromkeys([0, *limits])
        if args.prediction_groups:
            # Fold lambda into the transition here, independently of the Rust backup.
            # Each callback uses CPU NumPy, including when Latent runs on CUDA.
            for size in dict.fromkeys([None, *args.prediction_groups]):
                model = numpy_model(
                    weights, rows, gamma, args.trace_decay, batch_limit=size
                )
                name = (
                    "Rust + NumPy" if size is None else f"Rust + NumPy groups of {size}"
                )
                run = rust_call(model, list(range(len(rows))), options)
                reference_calls.append((name, run))
    else:
        call = reference(weights, rows, gamma, options, args.trace_decay)
        reference_calls.append(("JAX", call))
        if args.compare_precision:
            variants["JAX f32"] = reference(
                weights, rows, gamma, options, args.trace_decay, single=True
            )
        for size in dict.fromkeys(args.prediction_groups):
            call = reference(weights, rows, gamma, options, args.trace_decay, size)
            reference_calls.append((f"JAX groups of {size}", call))
    options = dict(options, trace_decay=args.trace_decay)
    inputs = {"weights": weights, "gamma": gamma}
    build, model = milliseconds(lambda: Latent(rows, cuda=args.cuda, **inputs))
    indices = list(range(len(rows)))
    calls = [("Rust", rust_call(model, indices, options))]
    schedules = ()
    if args.compare_kernels:
        schedules = ("tree", "grouped") if args.cuda is None else ("thread", "warp")
    for schedule in schedules:
        other = Latent(rows, cuda=args.cuda, schedule=schedule, **inputs)
        calls.append((f"Rust {schedule}", rust_call(other, indices, options)))
    for limit in limits:
        other = Latent(rows, cuda=args.cuda, projection_limit=limit, **inputs)
        calls.append((f"Rust cache {limit}", rust_call(other, indices, options)))
    if args.workers > 1:
        parallel = Latent(rows, workers=args.workers, **inputs)
        calls.append((f"Rust x{args.workers}", rust_call(parallel, indices, options)))
    if args.previous_module:
        previous = importlib.import_module(args.previous_module)
        old = previous.Latent(rows, cuda=args.cuda, workers=args.workers, **inputs)
        calls.append(("Previous", rust_call(old, indices, options)))
    calls.extend(reference_calls)
    if args.compare_precision:
        prefix = f"Rust x{args.workers}" if args.workers > 1 else "Rust"
        for precision in ("f32", "f32-compensated"):
            for schedule in ("auto", *schedules):
                single = Latent(
                    rows,
                    workers=args.workers,
                    cuda=args.cuda,
                    tree_precision=precision,
                    schedule=schedule,
                    **inputs,
                )
                label = prefix if schedule == "auto" else f"{prefix} {schedule}"
                variants[f"{label} {precision}"] = rust_call(single, indices, options)
    kind = "cue" if cue else "synthetic"
    name = f"{kind}, hidden {weights['hidden']}, depth {depth}"
    if not cue and args.actions != 4:
        name += f", {args.actions} actions"
    if args.candidates is not None:
        name += f", {args.candidates} candidates"
    if args.row_budgets:
        name += f", row budgets {args.row_budgets}"
    if args.trace_decay != 1:
        name += f", lambda {args.trace_decay}"
    result = compare_calls(
        name,
        calls,
        build,
        args.repeat,
        spread=args.spread,
        variants=variants,
        comparison=comparison,
    )
    if cue:
        hits = (result.action == 1 + np.arange(len(rows)) % 2).mean()
        print(f"Cue accuracy {hits:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 32, 128])
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--depth", type=int)
    parser.add_argument(
        "--actions", type=int, default=4, help="action slots for each synthetic model"
    )
    parser.add_argument(
        "--candidates",
        type=int,
        help="initial halving width, zero for the interior rule",
    )
    parser.add_argument(
        "--row-budgets",
        nargs="+",
        type=int,
        help="repeat these budgets across rows, each between zero and --budget",
    )
    parser.add_argument("--trace-decay", type=float, default=1.0)
    parser.add_argument("--compare-kernels", action="store_true")
    parser.add_argument(
        "--previous-module",
        help="also check and time a separately named native package",
    )
    parser.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require the configured Rust search to match or beat both JAX warm timings on every shape",
    )
    parser.add_argument(
        "--compare-precision",
        action="store_true",
        help="measure f32 trees too and report changes against the double-precision reference",
    )
    parser.add_argument("--compare-cache", nargs="+", type=int, default=[])
    parser.add_argument(
        "--prediction-groups",
        nargs="+",
        type=int,
        default=[],
        help="limit the rows per model call in the Rust + CPU NumPy reference (--native-only) or JAX",
    )
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument(
        "--spread", action="store_true", help="also report nearest-rank warm p95"
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="check the encoder and transitions with NumPy, then benchmark cached and uncached Rust",
    )
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--workers", type=int, default=1)
    device.add_argument("--cuda", type=int)
    args = parser.parse_args()
    if args.require_no_slower:
        if args.native_only:
            parser.error("the latency gate requires JAX")
        args.spread = True
    if args.actions <= 0 or (args.candidates is not None and args.candidates < 0):
        parser.error("expected positive actions and nonnegative candidates")
    if any(n < 0 or n > args.budget for n in args.row_budgets or ()):
        parser.error("every row budget must be between zero and --budget")
    if any(n <= 0 for n in args.prediction_groups):
        parser.error("prediction group sizes must be positive")
    if not args.native_only and any(args.batch % n for n in args.prediction_groups):
        parser.error("JAX prediction group sizes must divide the batch")
    if any(limit < 0 for limit in args.compare_cache):
        parser.error("cache limits must be nonnegative")
    if not 0 <= args.trace_decay <= 1:
        parser.error("trace decay must be in [0, 1]")
    if (
        min(args.batch, args.budget, args.repeat, args.workers, *args.widths) <= 0
        or args.repeat % 2 == 0
    ):
        parser.error("expected positive sizes and an odd number of repeats")
    if args.native_only:
        device = "CPU" if args.cuda is None else f"CUDA {args.cuda}"
        print(f"Rust {device}, NumPy reference and uncached Rust", flush=True)
    with planning_reference(args):
        run(args, parser)


def run(args, parser):
    # Fix the worker count before measuring. Forced kernels and cache sizes are diagnostics, even if they happen to win a shape.
    comparison = None
    if args.spread and not args.native_only:
        left = f"Rust x{args.workers}" if args.workers > 1 else "Rust"
        comparison = (Comparisons(), left, "JAX")
    if args.weights:
        weights = json.loads(args.weights.read_text())
        compare(args, weights, cues(args.batch), cue=True, comparison=comparison)
    for h in args.widths:
        compare(args, *generate(h, args.batch, args.actions), comparison=comparison)
    if comparison is not None:
        summary, left, right = comparison
        summary.report()
        expected = {(left, right): len(args.widths) + int(args.weights is not None)}
        if args.require_no_slower and (issues := summary.regressions(expected)):
            parser.error("\n".join(issues))


if __name__ == "__main__":
    main()
