"""Search batches of the take-away game with one tree per position.

The default uses the Rust extension. Choose `--backend jax` for the research reference in `research/jax` or `--backend auto` to allow a fallback to it.
Pass --precision f32 to search a single-precision table with the native and materialized backends. Rust evaluates --weights in f64 and narrows the resulting table, while JAX evaluates the network in f32. Add --compensated to retain rounding errors in native f32 backups.
Use --backend callback for live Python rules or --backend materialized to enumerate those rules once and search the resulting Rust table on CPU or CUDA. All backends accept --weights for a policy and value network exported by train_take_away.
"""

import argparse
import json
import math
import statistics
import time
from functools import partial
from importlib.util import find_spec
from pathlib import Path


def load_weights(path):
    """Validate the shared, row-major Burn export without loading a tensor library."""
    if path is None:
        return None
    model = json.loads(path.read_text())
    h = model["hidden"]
    data = model["data"]
    if (
        type(h) is not int
        or h < 1
        or model["inputs"] != 2
        or model["outputs"] != 4
        or len(data) != 7 * h + 4
        or not all(math.isfinite(x) for x in data)
    ):
        raise ValueError("invalid take-away network")
    return model


def jax_params(weights, *, double):
    if weights is None:
        return None
    import jax.numpy as jnp

    h = weights["hidden"]
    data = jnp.asarray(weights["data"], dtype=jnp.float64 if double else jnp.float32)
    w, b, v, c = jnp.split(data, [2 * h, 3 * h, 7 * h])
    return w.reshape(2, h), b, v.reshape(h, 4), c


def features():
    return [[n / 16, p] for n in range(16) for p in range(2)]


def predict(stones, player, moves=2, *, double=False, params=None):
    """Use exact terminal utilities, with optional learned two-action predictions."""
    import jax.numpy as jnp
    from arbolearn_jax import Prediction

    legal = jnp.arange(moves) < stones[:, None]
    black = jnp.where(stones == 0, 2 * player - 1, 0)
    value = jnp.stack([black, -black], axis=1).astype(
        jnp.float64 if double else jnp.float32
    )
    priors = legal.astype(value.dtype)
    if params is not None:
        if moves != 2:
            raise ValueError("expected two actions for this network")
        w, b, v, c = params
        x = jnp.stack([stones, player], axis=1).astype(value.dtype)
        x = x * jnp.asarray([1 / 16, 1], dtype=value.dtype)
        scores = jnp.maximum(x @ w + b, 0) @ v + c
        value = jnp.where(stones[:, None] == 0, value, scores[:, 2:])
        logits = scores[:, :2]
        mass = jnp.exp(logits - logits.max(-1, keepdims=True))
        priors = jnp.where(stones[:, None] > 1, mass, priors)
    return Prediction((stones, player), player, value, legal, priors)


def play(params, key, state, action, *, moves=2, double=False):
    import jax.numpy as jnp
    from arbolearn_jax import Transition

    del key
    stones, player = state
    child = predict(
        stones - action - 1, 1 - player, moves, double=double, params=params
    )
    return Transition(
        child, jnp.zeros_like(child.value), jnp.ones_like(child.value[:, 0])
    )


def states():
    """Index by 2 * stones + player. Keep all values in fixed player order."""
    for stones in range(16):
        for player in range(2):
            black = 2 * player - 1 if stones == 0 else 0
            yield {
                "player": player,
                "value": [black, -black],
                "legal": [stones >= 1, stones >= 2],
                "priors": [1.0, 1.0],
                "child": [2 * max(0, stones - take) + 1 - player for take in (1, 2)],
                "reward": [[0.0, 0.0], [0.0, 0.0]],
                "discount": [1.0, 1.0],
            }


def callback_model(states, *, cache=True, workers=1, weights=None):
    """Evaluate live decisions in batches without enumerating the state space."""
    from arbolearn_native import Mlp, Prediction, Recurrent, Transition

    network = Mlp(weights, actions=2, players=2) if weights is not None else None

    def estimate(positions):
        if network is not None:
            predicted = iter(
                network.predict(
                    ((n, p), p, [n / 16, p], [True, n >= 2]) for n, p in positions if n
                )
            )
        for n, p in positions:
            if n and network is not None:
                yield next(predicted)
            else:
                black = 2 * p - 1 if n == 0 else 0
                yield Prediction(
                    (n, p),
                    p,
                    [black, -black],
                    [1.0 if n >= take else None for take in (1, 2)],
                )

    def expand(batch):
        children = [(r.state[0] - r.action - 1, 1 - r.state[1]) for r in batch]
        for child in estimate(children):
            yield Transition(child, [0.0, 0.0], 1.0)

    def state_id(state):
        n, p = state
        return 2 * n + p

    return Recurrent(
        list(estimate(list(states))),
        expand,
        key=state_id if cache else None,
        workers=workers,
    )


def table_device(args, cli):
    from arbolearn_native import cuda_count

    if args.device == "cpu" or (args.device is None and args.workers > 1):
        return None
    if not cuda_count():
        if args.device is None:
            return None
        cli.error("native GPU search requires a CUDA build and a visible GPU")
    if args.workers != 1:
        cli.error("--workers is for CPU search")
    return 0


def convert_table(table, args, cli):
    """Narrow a finished f64 table, including any frozen network outputs."""
    if args.precision == "f64":
        return table
    if not hasattr(table, "to_f32"):
        cli.error("the installed arbolearn_native does not support f32 tables")
    try:
        return table.to_f32(compensated=args.compensated)
    except ValueError as error:
        cli.error(f"cannot convert the table to f32 ({error})")


def table_label(args, cuda):
    precision = args.precision + (" compensated" if args.compensated else "")
    if cuda is not None:
        return f"Rust CUDA {precision}"
    return f"Rust CPU {precision} (worker limit {args.workers})"


def callback(args, cli):
    if args.backend == "callback" and args.device not in (None, "cpu"):
        cli.error("live callback uses Rust CPU search, use materialized for CUDA")
    model = callback_model(
        [(8 + i, 0) for i in range(8)], workers=args.workers, weights=args.weights
    )
    roots = [i % 8 for i in range(args.batch)]
    label = f"Rust CPU with Python rules (worker limit {args.workers})"
    if args.backend == "materialized":
        cuda = table_device(args, cli)
        # At most 0..15 stones times two players, including terminal payoffs.
        if args.precision == "f32" and hasattr(model, "materialize_f32"):
            model = model.materialize_f32(
                max_states=32,
                workers=args.workers,
                cuda=cuda,
                compensated=args.compensated,
            )
        else:
            model = model.materialize(max_states=32, workers=args.workers, cuda=cuda)
            model = convert_table(model, args, cli)
        label = f"{table_label(args, cuda)} with materialized Python rules"

    def run():
        return model.search(roots, budget=args.budget, row_budgets=args.row_budgets)

    measure(args, run, label)


def native(args, cli):
    import arbolearn_native

    cuda = table_device(args, cli)
    # Older extensions can convert an existing table but cannot pack directly.
    compact = getattr(arbolearn_native, "F32Table", None)
    if (
        args.precision == "f32"
        and not args.weights
        and hasattr(compact, "from_columns")
    ):
        table = compact(
            states(), cuda=cuda, workers=args.workers, compensated=args.compensated
        )
    else:
        table = arbolearn_native.Table(
            states(),
            cuda=cuda,
            workers=args.workers,
            features=features() if args.weights else None,
            weights=args.weights,
        )
        table = convert_table(table, args, cli)
    roots = [2 * (8 + i % 8) for i in range(args.batch)]

    def run():
        return table.search(roots, budget=args.budget, row_budgets=args.row_budgets)

    measure(args, run, table_label(args, cuda))


def jax_search(args, cli):
    try:
        import jax
        import jax.numpy as jnp
        from arbolearn_jax import search
    except ModuleNotFoundError as error:
        if error.name not in {"jax", "arbolearn_jax"}:
            raise
        cli.error(
            "install the JAX reference from the repository root with "
            "python -m pip install ./research/jax"
        )

    double = args.precision == "f64"
    if double:
        jax.config.update("jax_enable_x64", True)
    if args.device == "cpu":
        jax.config.update("jax_platforms", "cpu")
    try:
        device = jax.devices(args.device)[0]
    except RuntimeError as error:
        cli.error(str(error))
    with jax.default_device(device):
        params = jax_params(args.weights, double=double)
        root = predict(
            8 + jnp.arange(args.batch, dtype=jnp.int32) % 8,
            jnp.zeros(args.batch, jnp.int32),
            double=double,
            params=params,
        )
        recurrent = partial(play, double=double)
        key = jax.random.key(0)
        budgets = jnp.array(args.row_budgets, jnp.int32) if args.row_budgets else None

        def run():
            return jax.device_get(
                search(
                    root,
                    params,
                    key,
                    recurrent,
                    budget=args.budget,
                    row_budgets=budgets,
                )
            )

        measure(
            args,
            run,
            f"JAX {device.platform} {root.value.dtype} ({device.device_kind})",
        )


def measure(args, run, device):
    result = run()
    samples = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        result = run()
        samples.append(time.perf_counter() - start)
    visits = sum(sum(map(int, row)) for row in result.visits)
    expected = sum(args.row_budgets) if args.row_budgets else args.batch * args.budget
    if visits != expected:
        raise RuntimeError("incomplete search")
    print(f"{device}, {args.batch} trees")
    print(f"8 stones, take {int(result.action[0]) + 1}, visits {result.visits[0]}")
    print(f"{visits:,} visits, {visits / statistics.median(samples):,.0f} visits/s")


def prefer_native(args):
    if args.device == "tpu" or find_spec("arbolearn_native") is None:
        return False
    if args.precision == "f32":
        from arbolearn_native import Table

        if not hasattr(Table, "to_f32"):
            return False
    if args.device == "gpu":
        from arbolearn_native import cuda_count

        return cuda_count() > 0
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--backend",
        choices=("auto", "jax", "native", "callback", "materialized"),
        default="native",
        help="use native Rust by default, jax for the research reference, or auto to allow a fallback to JAX",
    )
    cli.add_argument("--precision", choices=("f32", "f64"), default="f64")
    cli.add_argument(
        "--compensated",
        action="store_true",
        help="retain rounding errors in native or materialized f32 backups",
    )
    cli.add_argument(
        "--weights", type=Path, help="Burn policy/value JSON from train_take_away"
    )
    cli.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Rust CPU worker limit (above one selects CPU unless --device is set)",
    )
    cli.add_argument("--device", choices=("cpu", "gpu", "tpu"))
    cli.add_argument(
        "--batch",
        type=int,
        help="number of roots (default 32, or one per supplied budget)",
    )
    cli.add_argument(
        "--row-budgets",
        type=int,
        nargs="+",
        help="visits for each root, clipped to [0, budget]",
    )
    cli.add_argument("--budget", type=int, default=128)
    cli.add_argument("--repeat", type=int, default=5)
    args = cli.parse_args()
    try:
        args.weights = load_weights(args.weights)
    except (TypeError, KeyError, OSError, ValueError, OverflowError) as error:
        cli.error(f"invalid take-away weights ({error})")
    if args.batch is None:
        args.batch = len(args.row_budgets) if args.row_budgets else 32
    if args.row_budgets and len(args.row_budgets) != args.batch:
        cli.error("supply one budget per row")
    if min(args.batch, args.repeat) < 1 or not 0 <= args.budget <= 2**31 - 2:
        cli.error(
            "use a positive batch and repeat count and a budget in [0, 2147483646]"
        )
    if args.row_budgets:
        args.row_budgets = [min(args.budget, max(0, n)) for n in args.row_budgets]
    if args.backend == "auto":
        args.backend = "native" if prefer_native(args) else "jax"
    if args.workers < 1:
        cli.error("expected a positive worker limit")
    if args.backend == "callback" and args.precision == "f32":
        cli.error("live callback requires f64, use native, materialized or jax for f32")
    if args.compensated and (
        args.precision != "f32" or args.backend not in ("native", "materialized")
    ):
        cli.error(
            "--compensated requires --precision f32 with a native or materialized table"
        )
    if args.backend != "jax":
        if args.device == "tpu":
            cli.error("use --backend jax for TPU")
        if find_spec("arbolearn_native") is None:
            cli.error(
                "install the Rust extension from crates/device/python "
                "or select --backend jax for the reference"
            )
    if args.backend in ("callback", "materialized"):
        callback(args, cli)
    elif args.backend == "native":
        native(args, cli)
    else:
        if args.workers != 1:
            cli.error("--workers requires Rust CPU search")
        jax_search(args, cli)


if __name__ == "__main__":
    main()
