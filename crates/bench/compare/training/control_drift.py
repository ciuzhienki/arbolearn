"""Locate numerical divergence in complete CPU or CUDA fits, outside timing.

The first differing loss comes from ordinary fits. ReLU signs are f64
estimates from incoming weights on current states. The protocol exposes
neither the actual f32 gate bits nor the successor activations. Checking
independent Rust prefixes costs quadratic work and one process per prefix.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from control_config import (
    ENGINES,
    INFERENCE,
    METHODS,
    TASKS,
    call,
    check_build,
    check_programs,
    check_spec,
    configure,
    configure_jax,
    jax_options,
    process,
    profile_environment,
    read,
    replay_metadata,
    settings,
    validate_execution,
)

if TYPE_CHECKING:
    import numpy as np


@dataclass
class Fit:
    online: np.ndarray
    target: np.ndarray
    losses: np.ndarray
    path: np.ndarray | None = None
    issue: dict | None = None


def full_fit(record, online, target, losses):
    import numpy as np

    steps = record["problem"]["spec"]["steps"]
    size = len(record["weights"])
    fit = Fit(*(np.asarray(x, dtype=np.float32) for x in (online, target, losses)))
    for array, n in [(fit.online, size), (fit.target, size), (fit.losses, steps)]:
        if array.shape != (n,) or not np.isfinite(array).all():
            raise ValueError("invalid model or loss vector")
    if np.any(fit.losses < 0):
        raise ValueError("negative loss")
    return fit


def loss_difference(rust, jax):
    """Use the same absolute and relative tolerance as control_results."""
    import numpy as np

    if rust.shape != jax.shape or rust.ndim != 1 or not rust.size:
        raise ValueError("invalid loss vectors")
    gaps = np.abs(rust.astype(np.float64) - jax)
    limits = 5e-6 + 5e-5 * np.abs(jax.astype(np.float64))

    def first(mask):
        hits = np.flatnonzero(mask)
        if not len(hits):
            return None
        k = int(hits[0])
        return {
            "step": k + 1,
            "rust": float(rust[k]),
            "jax": float(jax[k]),
            "abs_gap": float(gaps[k]),
            "limit": float(limits[k]),
        }

    return {
        "first_loss_difference": first(gaps > 0),
        "first_loss_outside_tolerance": first(gaps > limits),
        "max_abs_loss": float(gaps.max()),
    }


def verify_prefix(full, current, steps):
    """Reject a changed draw order, configuration or evaluation problem."""
    if not 0 < steps <= full["spec"]["steps"]:
        raise ValueError("invalid replay length")
    n = full["spec"]["batch"] * steps
    expected = full | {
        "spec": full["spec"] | {"steps": steps},
        "samples": full["samples"][:n],
    }
    if current != expected:
        raise ValueError("problem changed across prefixes")


def snapshots(program, spec, *, cuda=False, environment=None, trace=True):
    import numpy as np

    def replay(count):
        request = spec | {"steps": count}
        with process(
            [program.resolve(), json.dumps(request), "--serve"], env=environment
        ) as worker:
            record = read(worker)
            check_build(record, "gpu" if cuda else "cpu", False)
            check_spec(record, request)
            # The protocol exports weights from a separate fresh fit.
            weights = call(worker, "verify")
            losses = call(worker, {"train": 1})["losses"]
        return record, full_fit(record, weights["online"], weights["target"], losses)

    n = spec["steps"]
    full, fit = replay(n)
    if not trace:
        return full, fit
    path = np.empty((n + 1, len(fit.online)), dtype=np.float32)
    path[0] = full["weights"]
    for i in range(1, n + 1):
        if i == n:
            current = fit
        else:
            record, current = replay(i)
            for key in ("weights", "build", "model_transfer"):
                if record[key] != full[key]:
                    raise ValueError(f"{key} changed across prefixes")
            verify_prefix(full["problem"], record["problem"], i)
            mismatch = np.flatnonzero(current.losses != fit.losses[:i])
            if len(mismatch):
                fit.issue = {
                    "kind": "prefix_loss",
                    "prefix": i,
                    "step": int(mismatch[0]) + 1,
                }
                return full, fit
        path[i] = current.online
        if not np.array_equal(current.target, path[i - i % spec["sync"]]):
            fit.issue = {"kind": "prefix_target", "prefix": i}
            return full, fit
    fit.path = path
    return full, fit


def collector(oracle, spec, *, checked, powi, static, unroll):
    """Collect post-update parameters with the requested loop and refresh schedule."""
    import jax
    import jax.numpy as jnp

    start, step = oracle.updates(spec, checked=checked, powi=powi)

    def collect(state, batch):
        state, value = step(state, batch)
        return state, (state[0], value)

    @jax.jit
    def run(weights, rows):
        state = start(weights)
        if not static:
            return jax.lax.scan(collect, state, rows, unroll=unroll)
        models, costs = [], []
        for i, batch in enumerate(rows, start=1):
            state, loss = step(state, batch, refresh=i % spec["sync"] == 0)
            models.append(state[0])
            costs.append(loss)
        path = jax.tree.map(lambda *xs: jnp.stack(xs), *models)
        return state, (path, jnp.stack(costs))

    return run


def peer(record, options, *, trace=True):
    import control_jax as oracle
    import jax
    import numpy as np

    spec = record["problem"]["spec"]
    (weights, batches, _, host), _ = oracle.prepare(record | options)
    kwargs = {
        "checked": record["build"]["checked_gradients"],
        "static": options["jax_static"],
        "unroll": options["jax_unroll"],
        "powi": options["jax_powi"],
    }
    train = oracle.trainer(spec, **kwargs)
    ordinary = oracle.fit_function(train, weights, batches, host)
    reference, losses = jax.device_get(ordinary())
    if host is None:
        if int(reference[-1]) != spec["steps"]:
            raise ValueError("unexpected JAX update count")
        online, target = (
            np.concatenate([x.ravel() for x in model]) for model in reference[:2]
        )
    else:
        online, target = reference
    fit = full_fit(record, online, target, losses)
    if not trace:
        return fit

    # Extra outputs can change fusion. Verify all ordinary outputs, including
    # moments for resident fits. The packed schedule exports just both models.
    run = collector(oracle, spec, **kwargs)
    if host is None:
        state, (models, costs) = jax.device_get(run(weights, batches))
    else:
        # A trace returns a pytree of models and losses. Only the ordinary
        # benchmark wrapper expects a single vector of scalar losses.
        packed = oracle.packed_trainer(run, weights)
        state, (models, costs) = jax.device_get(packed(jax.device_put(host), batches))
    same_state = all(jax.tree.leaves(jax.tree.map(np.array_equal, state, reference)))
    return checked_path(fit, record, models, costs, same_state)


def checked_path(fit, record, models, costs, same_state):
    """Keep the ordinary result if the additional outputs changed execution."""
    import numpy as np

    spec = record["problem"]["spec"]
    if costs.shape != fit.losses.shape:
        raise ValueError("incomplete collected losses")
    mismatch = np.flatnonzero(costs != fit.losses)
    if len(mismatch) or not same_state:
        fit.issue = {
            "kind": "collector_mismatch",
            "first_loss_step": int(mismatch[0]) + 1 if len(mismatch) else None,
            "final_state_equal": same_state,
        }
        return fit
    flat = np.concatenate(
        [np.asarray(x).reshape(len(costs), -1) for x in models], axis=1
    )
    path = np.vstack((np.asarray(record["weights"], np.float32), flat))
    n = spec["steps"]
    if not np.isfinite(path).all() or not np.array_equal(path[n], fit.online):
        fit.issue = {"kind": "collector_online"}
        return fit
    if not np.array_equal(path[n - n % spec["sync"]], fit.target):
        fit.issue = {"kind": "collector_target"}
        return fit
    fit.path = path
    return fit


def divergence(problem, paths, losses):
    """Recompute preactivations in f64 as a diagnostic of branch sensitivity."""
    import numpy as np

    rust, jax = paths
    if not all(np.isfinite(x).all() for x in (*paths, *losses)):
        raise ValueError("nonfinite trajectory")
    s = problem["spec"]
    if (
        rust.shape != jax.shape
        or rust.ndim != 2
        or len(rust) != s["steps"] + 1
        or any(x.shape != (s["steps"],) for x in losses)
        or not np.array_equal(rust[0], jax[0])
    ):
        raise ValueError("trajectory shape or initialization mismatch")
    delta = np.max(np.abs(rust - jax), axis=1)
    hidden = s["hidden"]
    features = np.asarray(problem["features"], dtype=np.float32).astype(np.float64)
    samples = np.asarray([x["state"] for x in problem["samples"]]).reshape(
        s["steps"], s["batch"]
    )
    split = features.shape[1] * hidden

    def affine(row, x):
        return x @ row[:split].reshape(-1, hidden) + row[split : split + hidden]

    witness = None
    changes = 0
    for t, index in enumerate(samples):
        x = features[index]
        a, b = affine(rust[t], x), affine(jax[t], x)
        different = (a > 0) != (b > 0)
        if not different.any():
            continue
        changes += 1
        if witness is None:
            r, h = np.argwhere(different)[0]
            witness = {
                "step": t + 1,
                "state": int(index[r]),
                "unit": int(h),
                "rust": float(a[r, h]),
                "jax": float(b[r, h]),
                "weight_gap_before": float(delta[t]),
                "weight_gap_after": float(delta[t + 1]),
            }
    changed = np.flatnonzero(delta)
    return {
        "first_relu": witness,
        "steps_with_relu_difference": changes,
        "first_weight_difference_step": int(changed[0]) if len(changed) else None,
        "max_abs_weight": float(delta.max()),
        "final_abs_weight": float(delta[-1]),
        "max_abs_loss": float(np.max(np.abs(losses[0] - losses[1]))),
    }


def compare(problem, rust, jax):
    """Always report the ordinary fits even if collecting a path changed one."""
    import numpy as np

    result = loss_difference(rust.losses, jax.losses)
    result["final_abs_weight"] = float(np.max(np.abs(rust.online - jax.online)))
    result["target_abs_weight"] = float(np.max(np.abs(rust.target - jax.target)))
    issues = {
        name: fit.issue for name, fit in (("rust", rust), ("jax", jax)) if fit.issue
    }
    if issues:
        result.update(trace_status="unavailable", trace_issues=issues)
    elif rust.path is None or jax.path is None:
        result["trace_status"] = "not_requested"
    else:
        summary = divergence(problem, (rust.path, jax.path), (rust.losses, jax.losses))
        result = summary | result
        result["trace_status"] = "matched_losses_and_endpoints"
    return result


def options(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("--task", choices=TASKS, default="lake")
    cli.add_argument("--engine", choices=ENGINES, default="burn")
    cli.add_argument(
        "--inference",
        choices=INFERENCE,
        default="resident",
        help="match the original replay spec and prediction setup",
    )
    cli.add_argument("--cuda", action="store_true", help="require GPU 0 for both fits")
    cli.add_argument(
        "--jax-powi",
        action=argparse.BooleanOptionalAction,
        help="select integer powers or native powers only (default compares both)",
    )
    cli.add_argument(
        "--jax-static",
        action="store_true",
        help="compile an explicit whole fit with static target refreshes",
    )
    cli.add_argument(
        "--jax-compact",
        action=argparse.BooleanOptionalAction,
        help="pack live successors (default for static fits). A scan pads to the largest step",
    )
    cli.add_argument(
        "--jax-unroll",
        type=int,
        default=1,
        help="updates per scan iteration, 0 expands the whole scan",
    )
    cli.add_argument(
        "--loss-only",
        action="store_true",
        help="compare ordinary loss vectors and final models without collecting trajectories",
    )
    cli.add_argument("--method", choices=METHODS, default="double")
    cli.add_argument("--seed", type=int, default=41)
    cli.add_argument(
        "--workers",
        type=int,
        help="logical CPU budget (CPU default 1, GPU inherits affinity)",
    )
    for k, n in [
        ("steps", 128),
        ("hidden", 31),
        ("batch", 17),
        ("sync", 8),
    ]:
        cli.add_argument("--" + k, type=int, default=n)
    cli.set_defaults(
        boundary="fit",
        warmup=1,
        repeat=1,
        jax_cpu_dispatch="auto",
    )
    args = cli.parse_args(argv)
    validate_execution(cli, args, args.cuda, [args.seed])
    return args


def run(args):
    result = configure(args, cuda=args.cuda)
    spec = settings(args, args.task, args.method, args.seed)
    # Finish all independent Rust workers before JAX initializes CUDA.
    record, rust = snapshots(
        args.program,
        spec,
        cuda=args.cuda,
        environment=profile_environment(result),
        trace=not args.loss_only,
    )
    import jax

    configure_jax(jax)
    if jax.default_backend() != record["backend"]:
        raise ValueError("wrong JAX comparison device")
    modes = (False, True) if args.jax_powi is None else (args.jax_powi,)
    result.update(
        **replay_metadata(record, spec),
        **jax_options(args),
        backend=record["backend"],
        build=record["build"],
        jax=jax.__version__,
        model_transfer=record["model_transfer"],
        loss_only=args.loss_only,
        power_modes=["powi" if powi else "power" for powi in modes],
        relu_scope="f64_estimate_from_incoming_weights_on_current_states",
    )
    for powi in modes:
        request = jax_options(args) | {"jax_powi": powi}
        actual = peer(record, request, trace=rust.path is not None)
        result["powi" if powi else "power"] = compare(record["problem"], rust, actual)
    check_programs(result, args)
    return result


def main():
    print(json.dumps(run(options()), allow_nan=False))


if __name__ == "__main__":
    main()
