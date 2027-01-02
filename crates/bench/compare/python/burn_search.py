"""Check solved moves and predictions with NumPy, or compare searches with JAX and Mctx."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from burn_net import BOARD, PLANES, SLOTS, host_parameters, reference

BUDGETS = (8, 32, 128)
MATCHED = ("Pgx", "Gumbel", "Reconsider")
MODES = ("Graph", "Tree", "Bounded", *MATCHED)


def verify(positions, states, params, engines):
    import jax
    from neural_bench import evaluate

    # Pgx has its own player IDs. The features and scalar value refer to the mover.
    expected = np.asarray([p["features"] for p in positions], np.float32)
    np.testing.assert_array_equal(
        expected, np.asarray(states.observation).reshape(len(positions), -1)
    )
    logits, values = evaluate(params, states)
    priors = np.asarray(jax.nn.softmax(logits, -1))
    legal = np.asarray(states.legal_action_mask)
    check_predictions(positions, engines, legal, priors, values)


def check_predictions(positions, engines, legal, priors, values):
    for engine in engines:
        rows = engine["predictions"]
        scores = np.asarray([row["value"] for row in rows])
        probabilities = np.zeros_like(priors)
        for i, (position, row) in enumerate(zip(positions, rows, strict=True)):
            slots = [action for action, _ in position["values"]]
            np.testing.assert_array_equal(slots, np.flatnonzero(legal[i]))
            if len(slots) != len(row["priors"]):
                raise ValueError("incomplete Rust predictions")
            probabilities[i, slots] = row["priors"]
        np.testing.assert_allclose(scores, values, rtol=0, atol=2e-5, equal_nan=False)
        np.testing.assert_allclose(
            probabilities, priors, rtol=0, atol=2e-5, equal_nan=False
        )
        print(
            f"{engine['name']} max error, value {np.max(np.abs(scores - values)):.4g}, "
            f"legal prior {np.max(np.abs(probabilities - priors)):.4g}",
            flush=True,
        )


def numpy_roots(positions, params):
    """Replay each placement without Pgx. Check mover-relative features and legal actions."""
    from panel_check import captures, replay_board

    if not positions:
        raise ValueError("missing positions")
    x = []
    scores = np.full((len(positions), SLOTS), -2, np.int8)
    for i, position in enumerate(positions):
        board, player = replay_board(position["moves"])
        legal = [s for s in range(64) if captures(board, s, player)]
        slots = [a for a, _ in position["values"]]
        if len(legal) < 2 or slots != legal:
            raise ValueError(f"wrong legal moves at position {i}")
        for a, score in position["values"]:
            if type(a) is not int or type(score) is not int or score not in (-1, 0, 1):
                raise ValueError("expected integer slots and solved scores")
            scores[i, a] = score
        cells = np.asarray(board) * player
        features = np.stack([cells == 1, cells == -1], -1)
        np.testing.assert_array_equal(features.ravel(), position["features"])
        x.append(features)
    features = np.asarray(x, np.float32).reshape(-1, BOARD, BOARD, PLANES)
    out = reference(params, features)
    logits = np.where(scores > -2, out[:, :SLOTS], -np.inf)
    prior = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores, prior / prior.sum(axis=1, keepdims=True), out[:, -1]


def timed(fn, inputs):
    import jax

    start = time.perf_counter()
    choices = jax.device_get(fn(*inputs))
    return choices, (time.perf_counter() - start) * 1000


def measure(params, states, budget, repeat):
    import jax
    from neural_bench import players

    # Both compiled functions read resident parameters and return one action per root to the host.
    inputs = params, states, jax.random.key(0)
    jax.block_until_ready(inputs)
    functions = players(budget, None)
    initial = [timed(fn, inputs) for fn in functions]
    times = [[ms] for _, ms in initial]
    for i in range(repeat):
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            actions, ms = timed(functions[k], inputs)
            np.testing.assert_array_equal(actions, initial[k][0])
            times[k].append(ms)
    return [(moves, t) for (moves, _), t in zip(initial, times, strict=True)]


def legal_range(tree, node_index):
    """Exclude padding from the range of completed values in Mctx."""
    import jax.numpy as jnp
    import mctx

    default = mctx.qtransform_completed_by_mix_value(tree, node_index)
    logits = tree.children_prior_logits[node_index]
    legal = logits > jnp.finfo(logits.dtype).min / 2
    visits = tree.children_visits[node_index]
    # An unvisited legal slot still has the same mixed value as the padding.
    full = legal.any() & (jnp.logical_not(legal) | (visits > 0)).all()
    q = tree.qvalues(node_index)
    low = jnp.where(legal, q, jnp.inf).min()
    high = jnp.where(legal, q, -jnp.inf).max()
    norm = (q - low) / jnp.maximum(high - low, 1e-8)
    scaled = (50.0 + visits.max()) * 0.1 * jnp.where(legal, norm, 0)
    return jnp.where(full, scaled, default)


def targets(params, states, budget, transform, *, reconsider=False):
    import jax
    from arbolearn_jax import search
    from neural_bench import prediction, recurrent

    # Compare training targets and recommendations outside the timed calls.
    @jax.jit
    def run(params, state):
        result = search(
            prediction(params, state),
            params,
            jax.random.key(0),
            recurrent,
            budget=budget,
            transform=transform,
            reconsider=reconsider,
        )
        mover = state.current_player
        return (
            result.action,
            result.improved,
            result.policy_value[np.arange(mover.size), mover],
        )

    return jax.device_get(run(params, states))


def labels(row, legal):
    policy = np.zeros(legal.shape, np.float64)
    rows = row["targets"]
    if not isinstance(rows, list) or len(rows) != len(legal):
        raise ValueError("missing training targets")
    for i, target in enumerate(rows):
        seen = set()
        for slot, p in target["policy"]:
            if (
                type(slot) is not int
                or slot in seen
                or not 0 <= slot < legal.shape[1]
                or not legal[i, slot]
                or type(p) not in (int, float)
                or not 0 <= p <= 1
            ):
                raise ValueError("invalid policy slot")
            seen.add(slot)
            policy[i, slot] = p
    np.testing.assert_allclose(policy.sum(-1), 1, rtol=0, atol=1e-6, equal_nan=False)
    values = np.asarray([r["value"] for r in rows])
    if (
        values.shape != (len(legal),)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or np.any(np.abs(values) > 1.000001)
    ):
        raise ValueError("invalid training values")
    return np.asarray(row["actions"]), policy, values


def differences(row, expected, strict, legal, label="JAX"):
    actions, policies, values = expected
    _, actual, observed = labels(row, legal)
    delta = np.abs(values - observed)
    errors = np.abs(actual - policies).max(-1)
    if not (np.isfinite(delta).all() and np.isfinite(errors).all()):
        raise ValueError("invalid training targets")
    print(
        f"  {np.count_nonzero(actions != row['actions'])} actions differ from {label} "
        f"with the same transform, max policy/value error "
        f"{errors.max():.4g}/{delta.max():.4g}, "
        f"{np.count_nonzero(np.maximum(errors, delta) > 2e-5)} rows above tolerance",
        flush=True,
    )

    if strict:
        np.testing.assert_array_equal(actions, row["actions"])
        np.testing.assert_allclose(errors, 0, rtol=0, atol=2e-5, equal_nan=False)
        np.testing.assert_allclose(delta, 0, rtol=0, atol=2e-5, equal_nan=False)


def report(label, scores, moves, times, baseline=None, work=None):
    actions = np.asarray(moves)
    n, slots = scores.shape
    if (
        actions.shape != (n,)
        or actions.dtype.kind not in "iu"
        or np.any((actions < 0) | (actions >= slots))
    ):
        raise ValueError("invalid action slots")
    chosen = scores[np.arange(n), actions]
    if np.any(chosen < -1):
        raise ValueError("illegal move")
    regret = scores.max(-1) - chosen
    times = np.asarray(times)
    if (
        times.ndim != 1
        or len(times) < 2
        or times.dtype.kind not in "iuf"
        or not np.isfinite(times).all()
        or min(times) < 0
    ):
        raise ValueError("invalid times")
    if work is not None:
        inference = np.asarray(work.get("inference"))
        if (
            inference.shape != times.shape
            or inference.dtype.kind not in "iuf"
            or not np.isfinite(inference).all()
            or np.any(inference < 0)
            or np.any(inference > times)
        ):
            raise ValueError("invalid evaluator times")
        calls, rows, changes = (work.get(k) for k in ("calls", "rows", "changes"))
        if (
            any(type(k) is not int for k in (calls, rows, changes))
            or not 0 <= changes < calls <= rows
            or rows < n
        ):
            raise ValueError("invalid evaluator counts")
    print(
        f"{label}, first/median {times[0]:.4f}/{statistics.median(times[1:]):.4f} ms, "
        f"optimal {np.count_nonzero(regret == 0)}/{n}, regret {regret.mean():.6f}"
        + (
            ""
            if baseline is None
            else f", changed {np.count_nonzero(actions != baseline)}"
        )
        + (
            ""
            if work is None
            else f", {work['calls']} calls, {work['rows']} evaluations, "
            f"{work['changes']} batch size changes, "
            f"{statistics.median(work['inference'][1:]):.4f} ms in evaluator"
        ),
        flush=True,
    )


def variants(engine, budget):
    rows = [r for r in engine["search"] if r["budget"] == budget]
    modes = {row["mode"]: row for row in rows}
    if (
        len(engine["search"]) != len(BUDGETS) * len(MODES)
        or len(rows) != len(MODES)
        or set(modes) != set(MODES)
    ):
        raise ValueError("missing or duplicate Rust variant")
    return modes


def compare_numpy(data, strict):
    """Check exported searches and paired budget changes without compiling a JAX search."""
    positions, engines = data["positions"], data["implementations"]
    if not engines:
        raise ValueError("missing Rust results")
    scores, priors, values = numpy_roots(positions, host_parameters(data))
    legal = scores > -2
    check_predictions(positions, engines, legal, priors, values)
    past = {}
    for budget in BUDGETS:
        print(f"Budget {budget}", flush=True)
        first = {}
        for engine_index, engine in enumerate(engines):
            rows = variants(engine, budget)
            for name in MODES:
                row = rows[name]
                label = f"{engine['name']} {name}"
                report(label, scores, row["actions"], row["ms"], work=row)
                outcomes = scores[np.arange(len(scores)), row["actions"]]
                key = (engine_index, name)
                if key in past:
                    delta = outcomes - past[key]
                    print(
                        f"  vs previous budget, better {(delta > 0).sum()}, "
                        f"worse {(delta < 0).sum()}, same {(delta == 0).sum()}",
                        flush=True,
                    )
                past[key] = outcomes
                if not engine_index:
                    first[name] = (
                        labels(row, legal) if name in MATCHED else row["actions"]
                    )
                elif name in MATCHED:
                    differences(row, first[name], strict, legal, engines[0]["name"])
                elif strict:
                    np.testing.assert_array_equal(row["actions"], first[name])


def compare(data, repeat, strict):
    import jax
    import othello_net as net
    from burn_net import parameters
    from neural_bench import players

    params = parameters(data)
    positions = data["positions"]
    states, _, scores = net.dataset(positions)
    scores = np.asarray(scores)
    engines = data["implementations"]
    if not engines:
        raise ValueError("missing Rust results")
    verify(positions, states, params, engines)
    for budget in BUDGETS:
        print(f"Budget {budget}", flush=True)
        (ours, first), (external, second) = measure(params, states, budget, repeat)
        report("JAX", scores, ours, first)
        report("Mctx", scores, external, second)
        reference = {
            "Pgx": targets(params, states, budget, "standardized"),
            "Gumbel": targets(params, states, budget, "gumbel"),
            "Reconsider": targets(params, states, budget, "gumbel", reconsider=True),
        }
        np.testing.assert_array_equal(ours, reference["Pgx"][0])
        _, alternate = players(budget, None, qtransform=legal_range)
        masked = np.asarray(alternate(params, states, jax.random.key(0)))
        same_scale = reference["Gumbel"][0]
        dynamic = reference["Reconsider"][0]
        if strict:
            np.testing.assert_array_equal(masked, dynamic)
        print(
            f"Mctx differences from JAX Gumbel, default {np.count_nonzero(external != same_scale)}, "
            f"legal range only {np.count_nonzero(masked != same_scale)}, "
            f"changed {np.count_nonzero(masked != external)}, "
            f"also reconsider ties {np.count_nonzero(masked != dynamic)}",
            flush=True,
        )
        choices = {}
        for engine in engines:
            rows = variants(engine, budget)
            for name, baseline in [
                ("Graph", rows["Tree"]["actions"]),
                ("Tree", rows["Bounded"]["actions"]),
                ("Bounded", rows["Pgx"]["actions"]),
                ("Pgx", ours),
                ("Gumbel", external),
                ("Reconsider", masked),
            ]:
                r = rows[name]
                report(
                    f"{engine['name']} {name}",
                    scores,
                    r["actions"],
                    r["ms"],
                    np.asarray(baseline),
                    r,
                )
                if strict:
                    np.testing.assert_array_equal(
                        choices.setdefault(name, r["actions"]), r["actions"]
                    )
                if name in reference:
                    differences(r, reference[name], strict, scores > -2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument(
        "--backend",
        choices=("jax", "numpy"),
        default="jax",
        help="numpy replays positions, checks exported networks and compares Rust search snapshots. jax also runs JAX search and Mctx",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require matching actions and training targets across comparable implementations",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if args.backend == "numpy":
        compare_numpy(json.loads(args.input.read_text()), args.strict)
        return
    import jax

    print(f"JAX {jax.__version__} on {jax.devices()[0].device_kind}", flush=True)
    with jax.default_matmul_precision("highest"):
        compare(json.loads(args.input.read_text()), args.repeat, args.strict)


if __name__ == "__main__":
    main()
