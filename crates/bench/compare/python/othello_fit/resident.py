"""Check an Othello --resident-search record against the JAX tree.

Both timers begin with weights and initial predictions resident. Every run
starts a fresh tree and ends with one action per root on the host.
"""

import argparse
import json
import math
import os
import statistics
import time
from contextlib import nullcontext
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from . import paired


def latency(values):
    times = list(values)
    if not times or not all(
        isinstance(x, Real) and not isinstance(x, bool) and 0 < x < math.inf
        for x in times
    ):
        raise ValueError("missing or invalid timings")
    times.sort()
    return statistics.median(times), times[math.ceil(len(times) * 0.95) - 1]


def grade(scores, actions):
    if actions.shape != (len(scores),) or not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("missing or non-integer actions")
    if (actions < 0).any() or (actions >= scores.shape[1]).any():
        raise ValueError("action outside the board")
    picked = scores[np.arange(len(actions)), actions]
    if (picked < -1).any():
        raise ValueError("illegal action")
    loss = scores.max(axis=1) - picked
    return int((loss == 0).sum()), int(loss.sum())


def storage(expected, stats):
    """Estimate live data for one action call with inputs already resident."""
    if stats is None:
        raise ValueError("compiler did not report device storage")

    def compiler_bytes(n):
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
            raise ValueError("invalid compiler byte count")
        return int(n)

    args = compiler_bytes(stats.argument_size_in_bytes)
    output = compiler_bytes(stats.output_size_in_bytes)
    temp = compiler_bytes(stats.temp_size_in_bytes)
    shared = compiler_bytes(stats.alias_size_in_bytes)
    batch = expected.get("batch")
    tree = expected.get("tree_bytes")
    workspace = expected.get("workspace_bytes")
    network = expected.get("inference_bytes")
    # A nonempty search always allocates the tree and callback columns.
    # The network includes the input and output grids even if cuDNN needs
    # no scratch space. The JAX temporary and alias counts can be zero.
    if (
        any(type(n) is not int or n <= 0 for n in (batch, tree, workspace, network))
        or workspace <= tree
        or shared > min(args, output)
    ):
        raise ValueError("inconsistent buffer sizes")
    # The Rust workspace includes its trees. Reinstate the one u32
    # action word allocated for the caller. Neither estimate includes
    # driver state, graph metadata or cached allocator reservations.
    return {
        "jax_argument_bytes": args,
        "jax_temp_bytes": temp,
        "jax_output_bytes": output,
        "jax_alias_bytes": shared,
        "jax_working_bytes": temp + output - shared,
        "rust_working_bytes": workspace + network + 4 * batch,
    }


def player_swaps(cases, current_player):
    """Pgx samples player IDs. Rust numbers Black first and counts passes."""
    mover = np.asarray(current_player)
    if (
        mover.shape != (len(cases),)
        or not np.issubdtype(mover.dtype, np.integer)
        or not ((mover == 0) | (mover == 1)).all()
    ):
        raise ValueError("invalid Pgx player IDs")
    black_first = []
    for position in cases:
        player = len(position["moves"]) % 2
        if position.get("player", player) != player:
            raise ValueError("Rust player disagrees with history")
        black_first.append(player)
    return mover != np.asarray(black_first)


def discrepancies(native, actual, batch, actions, strict, *, swaps=None):
    """Check every supplied coordinate, including the player who did not act."""
    errors = {}
    for field, shape in [
        ("improved", (batch, actions)),
        ("policy_value", (batch, 2)),
        ("value", (batch, 2)),
        ("qvalues", (batch, actions, 2)),
    ]:
        if field in ("value", "qvalues") and field not in native:
            continue  # Early exports recorded policy targets only.
        a = np.asarray(native[field]).reshape(shape)
        b = np.asarray(getattr(actual, field))
        if b.shape != shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"invalid {field} column")
        if swaps is not None and field != "improved":
            # Reindex the player axis only. The action axis has the
            # same square order on both engines, even on a pass.
            flip = swaps.reshape((batch,) + (1,) * (b.ndim - 1))
            b = np.where(flip, b[..., ::-1], b)
        name = {"improved": "policy", "qvalues": "q"}.get(field, field)
        errors[name + "_error"] = float(np.abs(a - b).max())
        if strict:
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-5, err_msg=field)
    return errors


def regressions(result):
    """Select the Rust interface before looking at either timing."""
    native = result.get("queued_time") or result["device_time"]
    return [
        field
        for field in ("median_ms", "p95_ms")
        if native[field] > result["jax_time"][field]
    ]


def _gpu(jax):
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise ValueError("resident performance checks require JAX on GPU")
    return device


def compare(data, strict, memory=False, pairing=None):
    import jax

    if pairing:
        _gpu(jax)
    import othello_net as net
    from arbolearn_jax import search
    from burn_net import parameters
    from neural_bench import prediction, recurrent

    params = parameters(data)
    cases = data["positions"]
    test, _, scores = net.dataset(cases)
    scores = np.asarray(scores)
    expected = data["result"]
    batch, actions = scores.shape
    if (
        expected["precision"] != "f32"
        or type(expected["batch"]) is not int
        or expected["batch"] != batch
        or type(expected["budget"]) is not int
        or expected["budget"] <= 0
    ):
        raise ValueError("expected matching f32 predictions")
    np.testing.assert_array_equal(
        np.asarray([p["features"] for p in cases]),
        np.asarray(test.observation).reshape(batch, -1),
    )
    swaps = player_swaps(cases, test.current_player)
    root = prediction(params, test)
    inputs = jax.block_until_ready((root, params, jax.random.key(0)))
    budget = expected["budget"]

    def simulate(root, params, key):
        return search(root, params, key, recurrent, budget=budget)

    @jax.jit
    def play(root, params, key):
        return simulate(root, params, key).action

    now = time.perf_counter()
    initial = jax.device_get(play(*inputs))
    first_ms = 1e3 * (time.perf_counter() - now)

    def sample(count, warm=True):
        times = []
        for i in range(count + int(warm)):
            now = time.perf_counter()
            picked = jax.device_get(play(*inputs))
            ms = 1e3 * (time.perf_counter() - now)
            np.testing.assert_array_equal(initial, picked)
            if i or not warm:
                times.append(ms)
        return times

    if pairing:
        run, blocks, size = pairing
        timing = paired.alternate(run, sample, blocks, size)
        samples = timing["samples_ms"]
        times = [t for block in samples["jax"] for t in block]
    else:
        times = sample(len(expected["device_ms"]), warm=False)
    actual = jax.device_get(jax.jit(simulate)(*inputs))
    picked, visits, policy = actual.action, actual.visits, actual.improved
    np.testing.assert_array_equal(initial, picked)
    native = np.asarray(expected["actions"])
    if grade(scores, native) != (expected["optimal"], expected["regret"]):
        raise ValueError("inconsistent native scores")
    native_visits = np.asarray(expected["visits"]).reshape(batch, actions)
    native_policy = np.asarray(expected["improved"]).reshape(batch, actions)
    for n in (native_visits, visits):
        np.testing.assert_array_equal(n.sum(axis=1), budget)
        if np.any(n[scores < -1] != 0) or np.any(n < 0):
            raise ValueError("invalid visit count")
    for p in (native_policy, policy):
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-6)
        if np.any(p[scores < -1] != 0) or np.any(p < 0):
            raise ValueError("invalid policy")
    changes = int((native != picked).sum())
    paths = int((native_visits != visits).any(axis=1).sum())
    result = {
        "jax": jax.__version__,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "device": jax.devices()[0].device_kind,
        "math": data.get("math", "fma"),
        "tree_bytes": expected["tree_bytes"],
        "workspace_bytes": expected["workspace_bytes"],
        "inference_bytes": expected["inference_bytes"],
        "width": data["width"],
        "blocks": data["blocks"],
        "batch": batch,
        "budget": budget,
        "repeats": len(times),
        "different_actions": changes,
        "different_visits": paths,
        "jax_first_action_ms": first_ms,
        "player_swaps": int(swaps.sum()),
        **discrepancies(expected, actual, batch, actions, strict, swaps=swaps),
        "host_audit": expected["host_audit"],
    }
    if memory:
        stats = play.lower(*inputs).compile().memory_analysis()
        result.update(storage(expected, stats))
    engines = [("jax", times, grade(scores, picked))]
    quality = grade(scores, native)
    if pairing:
        result["paired"] = timing
        durations = [t for block in samples["queued"] for t in block]
        engines.append(("queued", durations, quality))
    else:
        engines.extend(
            [
                ("device", expected["device_ms"], quality),
                ("eager", expected["eager_ms"], quality),
                (
                    "host",
                    expected["host_ms"],
                    (expected["host_optimal"], expected["host_regret"]),
                ),
            ]
        )
        if "queued_ms" in expected:
            engines.append(("queued", expected["queued_ms"], quality))
    for name, durations, quality in engines:
        if len(durations) != len(times):
            raise ValueError(f"different repetition count for {name}")
        median, p95 = latency(durations)
        result[name + "_time"] = {"median_ms": median, "p95_ms": p95}
        result[name + "_score"] = {"optimal": quality[0], "regret": quality[1]}
    result["slower"] = regressions(result)
    print(json.dumps(result), flush=True)
    if strict:
        if changes or paths:
            raise AssertionError("different actions or visit rows")
        for field in ["different_actions", "different_visits"]:
            if expected["host_audit"][field]:
                raise AssertionError("host and resident Rust searches differ")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", type=Path, nargs="+")
    cli.add_argument("--strict", action="store_true")
    cli.add_argument(
        "--memory", action="store_true", help="report device buffer estimates"
    )
    cli.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require strict accuracy and both latency statistics on every case",
    )
    cli.add_argument(
        "--paired-runner",
        type=Path,
        help="recompute native results and alternate timing blocks with this Rust executable",
    )
    cli.add_argument("--pairs", type=int, default=20)
    cli.add_argument("--block-size", type=int, default=5)
    cli.add_argument(
        "--require-no-larger",
        action="store_true",
        help="require strict accuracy and no larger working buffer estimate",
    )
    args = cli.parse_args(argv)
    if args.paired_runner:
        try:
            paired.validate(args.pairs, args.block_size)
        except ValueError as e:
            cli.error(str(e))
    gate = args.require_no_slower or args.require_no_larger
    context = nullcontext()
    if gate or args.paired_runner:
        # Both saved measurements and live paired calls come from the CUDA
        # resident search on device zero. Cross-platform accuracy checks
        # remain available with --strict alone.
        import jax

        try:
            device = _gpu(jax)
        except ValueError as error:
            cli.error(str(error))
        context = jax.default_device(device)
    with context:
        failures = check_files(args, gate)
    if failures:
        cli.error("\n".join(failures))


def check_files(args, gate):
    failures = []
    strict = args.strict or gate
    memory = args.memory or args.require_no_larger
    for path in args.files:
        data = json.loads(path.read_bytes())
        if args.paired_runner:
            with paired.replay(args.paired_runner, path) as (current, request):
                data["result"] = current
                result = compare(
                    data, strict, memory, (request, args.pairs, args.block_size)
                )
        else:
            result = compare(data, strict, memory)
        if (
            args.require_no_larger
            and result["rust_working_bytes"] > result["jax_working_bytes"]
        ):
            failures.append(f"{path} larger working buffer estimate")
        if gate and ("value_error" not in result or "q_error" not in result):
            failures.append(f"{path} needs a full search export")
        if args.require_no_slower and result["slower"]:
            failures.append(f"{path} slower on {', '.join(result['slower'])}")
    return failures


if __name__ == "__main__":
    main()
