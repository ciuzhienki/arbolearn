"""Validate replay outcomes, then pool independent timing pairs and seeds."""

import math
import statistics
import sys
from pathlib import Path

import control_metrics
import numpy as np
from control_failure import (
    InvalidValue,
    assert_close,
    finite_column,
    number,
    stable_quality,
)
from control_report import worker_starts

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _regression.paired import compare_blocks, sign_probability, summarize
from _timing import p95

# Keep the existing driver entry points. CSV audits use the same functions
# without importing NumPy or initializing a worker.
clock_summary = control_metrics.clock_summary
policy_summary = control_metrics.policy_summary
scheduling_summary = control_metrics.scheduling_summary


def validate(result, problem, operation, repeats, *, worker=None):
    losses = result["losses"]
    values = result["values"]
    steps = problem["spec"]["steps"] if operation == "train" else 0
    sizes = [len(problem["legal"][s]) for s in problem["live"]]
    if [len(row) for row in values] != sizes:
        raise InvalidValue(
            "missing predictions or updates", operation, "values", worker=worker
        )
    if len(losses) != steps:
        raise InvalidValue(
            "missing predictions or updates",
            operation,
            "losses",
            worker=worker,
            actual=len(losses),
            reference=steps,
        )
    times = result["times_ns"]
    if (
        repeats < 1
        or len(times) != repeats
        or any(type(t) is not int or t <= 0 for t in times)
    ):
        raise ValueError("invalid control timings")
    dense = np.concatenate(values)
    message = "non-finite predictions or training loss"
    finite_column(dense, operation, "values", worker, message)
    finite_column(losses, operation, "losses", worker, message)
    if dense.ndim != 1 or np.shape(losses) != (steps,):
        raise ValueError("invalid Q or loss columns")
    for i, loss in enumerate(losses):
        if loss < 0:
            raise InvalidValue(
                "invalid Q or loss columns",
                operation,
                "losses",
                worker=worker,
                index=i,
                step=i + 1,
                actual=number(loss),
            )
    return dense


def repeat_gap(actual, reference, check, operation="train", field="losses", **context):
    """Compare reports for the same seed, even when both peers drift together."""
    delta = float(np.max(np.abs(actual - reference), initial=0.0))
    if check and delta:
        context.setdefault("comparison", "within_worker")
        assert_close(actual, reference, operation, field, **context)
    return delta


class Repeats:
    """Compare each request's final output to the initial warmup's final output."""

    def __init__(self, record, values, *, check=False, worker=None):
        self.check = check
        self.worker = worker
        self.warmup_ns = record["times_ns"]
        self.first_ns = self.warmup_ns[0]
        self.last_ns = record["times_ns"][-1]
        self.values = values
        self.losses = np.asarray(record["losses"])
        self.value_delta = self.loss_delta = 0.0

    def observe(self, record, values):
        losses = np.asarray(record["losses"])
        operation = "train" if len(self.losses) else "infer"
        self.value_delta = max(
            self.value_delta,
            repeat_gap(
                values,
                self.values,
                self.check,
                operation,
                "values",
                losses=(losses, self.losses) if len(losses) else None,
                worker=self.worker,
            ),
        )
        self.loss_delta = max(
            self.loss_delta,
            repeat_gap(losses, self.losses, self.check, operation, worker=self.worker),
        )
        self.last_ns = record["times_ns"][-1]


def compare_results(left, right, problem, operation, *, check_trace=False):
    def flat(data, worker):
        return validate(data, problem, operation, len(data["times_ns"]), worker=worker)

    a, b = flat(left, "rust"), flat(right, "peer")
    gap = {"max_abs_q": float(np.max(np.abs(a - b)))}
    steps = problem["spec"]["steps"] if operation == "train" else 0
    check_values, n = control_metrics.trace_scope(steps, check_trace)
    if check_values:
        losses = (left["losses"], right["losses"]) if operation == "train" else None
        assert_close(a, b, operation, "values", losses=losses)
    if operation == "train":
        x, y = (np.asarray(data["losses"]) for data in (left, right))
        # The first batch loss precedes any update. At minimum check a
        # post-update observation as well, even on long stochastic runs.
        assert_close(x[:n], y[:n], operation, "losses")
        gap.update(
            first_loss=float(abs(x[0] - y[0])),
            max_abs_loss=float(np.max(np.abs(x - y))),
            last_loss=float(abs(x[-1] - y[-1])),
        )
    return gap


def compare_weights(left, right, expected, *, check=True):
    """Always validate both snapshots. A long policy run reports drift."""
    gaps = {}
    for key in ("online", "target"):
        a, b = (np.asarray(data[key]) for data in (left, right))
        for name, weights in (("rust", a), ("peer", b)):
            if weights.shape != (expected,):
                raise InvalidValue("invalid exported model", "train", key, worker=name)
            finite_column(weights, "train", key, name, "invalid exported model")
        if check:
            assert_close(a, b, "train", key)
        gaps[key] = float(np.max(np.abs(a - b)))
    return gaps


def policy_margins(difference, problem, before, after):
    """Explain action changes using the very Q rows scored by the evaluator."""
    if not difference["states"]:
        return
    live = {state: i for i, state in enumerate(problem["live"])}
    for change in difference["states"]:
        state = change["state"]
        legal = problem["legal"][state]
        i = live[state]
        old, new = (legal.index(change[k]) for k in ("old", "new"))
        if old == new or any(
            row.index(max(row)) != selected
            for row, selected in [(before[i], old), (after[i], new)]
        ):
            raise ValueError("inconsistent greedy choice or legal order")
        # Measure preference for the chosen action over the other policy's
        # action. With more than two choices it need not be the runner-up.
        change["old_advantage"] = before[i][old] - before[i][new]
        change["new_advantage"] = after[i][new] - after[i][old]


def check_policy_difference(result, peer="jax", operation="train"):
    # The independent evaluations and the occupancy decomposition must
    # agree to rounding even if the learned policies differ.
    gap = result["policy_difference"]
    delta = result["rust"]["quality"]["mean"] - result[peer]["quality"]["mean"]
    if not math.isclose(delta, gap["mean_delta"], abs_tol=1e-9, rel_tol=1e-9):
        raise InvalidValue(
            "policy difference disagrees with evaluation",
            operation,
            "mean_delta",
            actual=number(gap["mean_delta"]),
            reference=number(delta),
        )
    attributed = math.fsum(s["contribution"] for s in gap["states"])
    if not math.isclose(
        delta, attributed + gap["residual"], abs_tol=1e-9, rel_tol=1e-9
    ):
        raise InvalidValue(
            "policy contributions do not sum to the reported change",
            operation,
            "contributions",
            actual=number(attributed + gap["residual"]),
            reference=number(delta),
        )


def distribution(values):
    """Nearest-rank P95, as in the timing comparison."""
    if not values:
        return None
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "p95": p95(values),
        "max": max(values),
    }


def sampling_summary(trial, operation, peer):
    """Describe all timed calls independently of the clock observations.

    The sum measures work inside the worker's timers. IPC, scoring and warmup
    fall outside it. The worker first call is part of warmup and may compile.
    Each warm block contributes one first call and at most one within-block
    ratio. Neither this comparison nor endpoint matching changes the samples.
    """
    summary = {}
    for name in ("rust", peer):
        series = trial[operation][name]
        blocks = series["blocks_ns"]
        first = (
            [run["first_ns"][operation][name] for run in trial["starts"]]
            if "starts" in trial
            else [series["first_ns"]]
        )
        totals = [sum(block) for block in blocks]
        summary[name] = {
            "timed_block_ns": distribution(totals) | {"by_block": totals},
            "block_first_ns": distribution([block[0] for block in blocks]),
            "block_first_over_rest": distribution(
                [b[0] / statistics.median(b[1:]) for b in blocks if len(b) > 1]
            ),
            "worker_first_ns": distribution(first),
        }
    return summary


def timing_gate_diagnostics(pairs, tests):
    """Resolution of one sign test at the strictest Holm threshold.

    At later ranks Holm can reject at a larger raw p. The power illustration
    assumes independent pairs with a 9/10 chance of a strictly slower result.
    It uses no measured signs and has no effect on any decision.
    """
    if min(pairs, tests) < 1:
        raise ValueError("positive pair and test counts required")
    minimum = None
    tail = power = 0
    for slower in range(pairs, 0, -1):
        ways = math.comb(pairs, slower)
        tail += ways
        if 20 * tests * tail > 1 << pairs:
            break
        minimum = slower
        # For a given sign pattern the probability is 9**slower / 10**pairs.
        power += ways * 9**slower
    # Under the null, zero or one exception has probability (n+1)/2**n.
    n = 1
    while 20 * tests * (n + 1) > 1 << n:
        n += 1
    return {
        "pairs": pairs,
        "tests": tests,
        "first_holm_threshold": 0.05 / tests,
        "min_slower_at_first_step": minimum,
        "one_exception_p": sign_probability(pairs - 1, pairs),
        "pairs_for_one_exception_at_first_step": n,
        "first_step_power_example": {
            "probability_slower": 0.9,
            "power": power / 10**pairs,
        },
    }


def maxima(rows):
    return {key: control_metrics.observed_max(x[key] for x in rows) for key in rows[0]}


def ready_times(trial, peer, operation):
    """Setup plus the first timed call, excluding process startup and scoring.

    Capture and lazy compilation put costs on opposite sides of the boundary.
    Sum within each worker before taking the median across processes.
    """
    return {
        name: statistics.median(
            run["setup_ns"][name] + run["first_ns"][operation][name]
            for run in trial["starts"]
        )
        if "starts" in trial
        else trial["setup_ns"][name] + trial[operation][name]["first_ns"]
        for name in ("rust", peer)
    }


def pool(pairs, peer, *, order=None, check_repeats=False):
    """One statistical sample per independent pair, with no extra seed votes."""
    if not pairs:
        raise ValueError("missing independent worker pairs")
    first = pairs[0]
    keys = first.keys() - {"cuda_libs"}
    keep = keys - {"setup_ns", "infer", "train", "memory", "weight_gap"}
    if any(
        p.keys() - {"cuda_libs"} != keys or any(p[k] != first[k] for k in keep)
        for p in pairs[1:]
    ):
        raise ValueError("changed replay, model or build across worker pairs")
    result = first.copy()
    names = ("rust", peer)
    result["setup_ns"] = {
        name: statistics.median(p["setup_ns"][name] for p in pairs) for name in names
    }
    result["memory"] = {
        name: maxima([p["memory"][name] for p in pairs]) for name in names
    }
    if "weight_gap" in first:
        result["weight_gap"] = maxima([p["weight_gap"] for p in pairs])
    if order is None:
        order = [bool(i % 2) for i in range(len(pairs))]
    result.update(worker_starts(pairs, names, order))
    for op, units in [
        ("infer", first["host_head"][0]),
        ("train", first["spec"]["steps"] * first["spec"]["batch"]),
    ]:
        rows = [p[op] for p in pairs]
        combined = rows[0].copy()
        combined["gap"] = maxima([r["gap"] for r in rows])
        if "policy_difference" in combined:
            # Equal returns can hide different greedy actions on a near tie.
            disagreements = []
            for i, row in enumerate(rows):
                diff = row["policy_difference"]
                result["starts"][i].setdefault("policy_difference", {})[op] = diff
                if diff["states"]:
                    disagreements.append(i)
            combined["policy_disagreement_pairs"] = disagreements
        if "diagnostics" in combined:
            combined["diagnostics"] = [r["diagnostics"] for r in rows]
        for name in names:
            samples = [row[name] for row in rows]
            if any(len(row["blocks_ns"]) != 1 for row in samples):
                raise ValueError("expected one block per worker pair")
            x = samples[0].copy()
            x.update(summarize([row["blocks_ns"][0] for row in samples], units))
            x["first_ns"] = statistics.median(row["first_ns"] for row in samples)
            # Initial warmup runs once per worker. Keep it in process order,
            # separate from the extra warmup before each measured block.
            if "warmup_ns" in x:
                x["warmup_ns"] = [s["warmup_ns"][0] for s in samples]
            stable_quality(samples, op, name)
            for field, delta, flatten in [
                ("values", "max_repeat_delta", np.concatenate),
                ("losses", "max_loss_repeat_delta", np.asarray),
            ]:
                initial = flatten(x[field])
                across = max(
                    repeat_gap(
                        flatten(s[field]),
                        initial,
                        check_repeats,
                        op,
                        field,
                        comparison="across_workers",
                        worker=name,
                        pair_index=i,
                        losses=(s["losses"], x["losses"])
                        if op == "train" and field == "values"
                        else None,
                    )
                    for i, s in enumerate(samples)
                )
                x[delta] = max(across, max(s[delta] for s in samples))
            combined[name] = x
        combined["paired"] = compare_blocks(
            combined["rust"]["blocks_ns"], combined[peer]["blocks_ns"]
        )
        result[op] = combined
    return result
