"""Replay the controller's numerical and timing checks without loading JAX."""

import math
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "crates/device/bench"))

from _regression.paired import compare_blocks, summarize, valid_block
from audits.control import memory_evidence
from control_config import pair_order
from control_metrics import ATOL, RTOL, observed_max

SIDES = ("rust", "jax")
F32 = struct.Struct("<f")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def f32(value):
    return F32.unpack(F32.pack(value))[0]


def outside(x, y):
    # NumPy compares f32 arrays. The printed witness widens the values.
    y = f32(y)
    return f32(abs(x - y)) > f32(f32(ATOL) + f32(f32(RTOL) * abs(y)))


def mismatch(gap, size):
    peak, bad = gap["max_abs"], gap["first"]
    require(finite(peak) and peak >= 0, "invalid maximum")
    if bad is not None:
        i, x, y = bad["index"], bad["actual"], bad["reference"]
        require(type(i) is int and 0 <= i < size, "invalid mismatch index")
        require(
            bad["abs_difference"] == abs(x - y) <= peak and outside(x, y),
            "incorrect mismatch values",
        )
        require(bad["tolerance"] == ATOL + RTOL * abs(y), "incorrect witness tolerance")
    return bad


def numerical(trial, spec, repeats):
    """Loss arrays belong to the last repeat. A zero repeat gap proves equality."""
    _, d, h, c = spec["shape"]
    sizes = {"params": (d + 1) * h + (h + 1) * c, "scores": 512 * c}
    initial = trial["reference_loss"]
    require(finite(initial) and initial >= 0, "invalid initial reference")
    checks = trial["checks"]
    require(set(checks) == {"0", "1", "33", "129"}, "incomplete trajectory")
    for name, check in checks.items():
        n = int(name)
        count = repeats if n == 33 else 1
        constant = initial_ok = repeat_ok = True
        for side in SIDES:
            row = check[side]
            losses = row["losses"]
            require(
                len(losses) == n and all(finite(x) and x >= 0 for x in losses),
                "bad losses",
            )
            quality = row["quality"]
            if spec["objective"] in ("mse", "joint"):
                require(
                    0 <= quality["mae"] <= quality["rmse"] < math.inf,
                    "invalid regression scores",
                )
            if spec["objective"] != "mse":
                acc = quality["accuracy"] * 512
                require(
                    0 <= acc <= 512
                    and int(acc) == acc
                    and 0 <= quality["ce"] < math.inf,
                    "invalid classification scores",
                )
            bad = mismatch(row["repeat"], count * n)
            repeat_ok &= bad is None
            stable = row["repeat"]["max_abs"] == 0
            constant &= stable
            if count == 1:
                require(stable, "single repeat changed")
            if n:
                first = row.get("first_loss_mismatch")
                if stable:
                    require(
                        (first is not None) == outside(losses[0], initial),
                        "initial loss check changed",
                    )
                if first:
                    require(
                        first["reference"] == initial
                        and outside(first["actual"], initial),
                        "invalid first loss witness",
                    )
                initial_ok &= first is None
        if spec["objective"] != "mse":
            correct = [check[k]["quality"]["accuracy"] * 512 for k in SIDES]
            require(
                abs(correct[0] - correct[1]) <= check["disagreements"] <= 512,
                "invalid classification disagreements",
            )
        gaps = check["gap"]
        bad = mismatch(gaps["losses"], n * count)
        pairs = list(zip(*(check[s]["losses"] for s in SIDES), strict=True))
        peak = max((abs(x - y) for x, y in pairs), default=0.0)
        require(peak <= gaps["losses"]["max_abs"], "loss gap below saved trace")
        if constant:
            first = next((i for i, (x, y) in enumerate(pairs) if outside(x, y)), None)
            require(peak == gaps["losses"]["max_abs"], "wrong maximum loss gap")
            require((first is None) == (bad is None), "incorrect loss match")
            if bad:
                require(
                    (bad["repeat"], bad["index"], bad["step"]) == (0, first, first + 1)
                    and pairs[first] == (bad["actual"], bad["reference"]),
                    "wrong first loss mismatch",
                )
        witnesses = [mismatch(gaps[k], size) for k, size in sizes.items()]
        if n == 0:
            require(gaps["params"]["max_abs"] == 0, "different initial weights")
        require(check["first_loss_ok"] is initial_ok, "incorrect first loss status")
        close = repeat_ok and initial_ok and bad is None and not any(witnesses)
        require(check["close"] is close, "incorrect numerical status")
    require(
        trial["matched"] is all(checks[n]["close"] for n in ("0", "1", "33")),
        "incorrect short status",
    )
    require(
        trial["trajectory_match"] is checks["129"]["close"], "incorrect long status"
    )


def validate(report, status, *, strict_exit=False):
    """Legacy summaries use the short verdict. Version 2 also requires step 129."""
    trials, spec = report["trials"], report["spec"]
    group = spec.get("group", False)
    boundary = "group" if group else "step"
    recorded = trials[0].get("gradient_graph", False)
    execution = report["execution"]
    require(
        type(recorded) is bool
        and execution.get("gradient_graph", recorded) is recorded,
        "invalid recording flag",
    )
    width = report.get("rolling_width")
    configured = execution.get("rolling_width")
    require(
        type(configured) is type(width) and configured == width,
        "different rolling configuration",
    )
    if spec["objective"] == "joint":
        require(width is None and not recorded, "invalid joint recording")
    update = "fit_prepared" if group else "update_prepared"
    cpu_plan = execution.get("cpu_plan", False)
    require(type(cpu_plan) is bool, "invalid CPU plan flag")
    columns = execution.get("packed_columns", False)
    require(
        type(columns) is bool
        and (not columns or (type(width) is int and 1 < width < 32)),
        "invalid replay columns",
    )
    if cpu_plan:
        require(width is None and not recorded, "recorded CPU plan")
        update = "CpuFit::fit" if group else "CpuFit::fit([batch])"
    elif width is not None:
        require(
            type(width) is int and 1 <= width <= 32 and 32 % width == 0,
            "invalid rolling width",
        )
        require(group is True and not recorded, "invalid rolling mode")
        update = "Sequence::finish"
    elif recorded:
        update = "CudaUpdate::fit" if group else "CudaUpdate::update"
    require(
        report["boundary"] == boundary
        and report["timed_updates"] == 32
        and report["timed_loss_reads"] == (1 if group else 32)
        and report["rust_update"] == update
        and report["jax_jit"] == ("scan" if group else "step")
        and report["resident_batches_at_timing"]
        == dict.fromkeys(SIDES, 33 if group else 16),
        "invalid completion contract",
    )
    require(
        report["atol"] == ATOL == 5e-6 and report["rtol"] == RTOL == 5e-5,
        "incorrect tolerances",
    )
    require(
        spec["objective"] in ("ce", "soft", "mse", "joint")
        and spec["shape"] in ([1, 12, 7, 3], [17, 12, 31, 3], [128, 32, 128, 8])
        and type(spec["seed"]) is int
        and 0 <= spec["seed"] < 2**64
        and ("group" not in spec or group is True)
        and spec["rate"] == 0.004
        and report["pairs"] == len(trials) > 0,
        "invalid training spec",
    )
    first = trials[0]
    gpu = first["backend"] == "gpu"
    require(first["backend"] in ("cpu", "gpu"), "unknown backend")
    require(
        execution["workers"] == (2 if gpu else 1)
        and (
            execution["affinity"] is None
            or len(execution["affinity"]) == execution["workers"]
        ),
        "wrong CPU allocation",
    )
    audit = report["powi"]
    repeats = 1 if audit else len(first["times_ns"]["rust"])
    order = pair_order(len(trials), spec["seed"])
    for t, reverse in zip(trials, order, strict=True):
        require(
            t["order"] == list(SIDES[::-1] if reverse else SIDES), "wrong pair order"
        )
        if "first_call_ns" in t or "first_call_ns" in first or width is not None:
            cold = t.get("first_call_ns")
            require(
                isinstance(cold, dict)
                and set(cold) == set(SIDES)
                and all(type(n) is int and n > 0 for n in cold.values())
                and "first_call_ns" in first,
                "missing warmup timings",
            )
        peer, build = t["jax"], t["build"]
        trial_width = t.get("rolling_width")
        require(
            type(trial_width) is type(width)
            and trial_width == width
            and t.get("gradient_graph", False if width is None else None) is recorded,
            "mixed recording modes",
        )
        require(
            t.get("packed_schedule", group if width is None else None) is group,
            "wrong resident schedule",
        )
        require(build.get("cpu_plan", False) is cpu_plan, "mixed CPU plans")
        require(build.get("packed_columns", False) is columns, "mixed replay columns")
        if cpu_plan:
            require(
                not gpu
                and build.get("mlp_plan") is True
                and build.get("cpu_fast") is True,
                "incompatible CPU plan",
            )
        if recorded or width is not None:
            require(
                gpu
                and build.get("row_losses") is True
                and build.get("cube_adam") is True,
                "incompatible CUDA recording",
            )
        require(
            peer["fixture"] == first["fixture"] == t["fixture"]
            and re.fullmatch("[0-9a-f]{64}", t["fixture"]),
            "fixture changed",
        )
        require(
            peer["backend"] == t["backend"] == first["backend"]
            and peer["jax"] == first["jax"]["jax"]
            and peer["boundary"] == boundary
            and peer["precision"] == "highest"
            and peer["powi"] is audit
            and peer["checked_gradients"] is True
            and peer["jit"] is True
            and peer["x64"] is False,
            "incompatible JAX worker",
        )
        require(
            build == first["build"]
            and build["checked_gradients"] is True
            and build["debug_assertions"] is False,
            "wrong Rust build",
        )
        if gpu:
            require(
                build.get("cube_blas") is True and build.get("eager_cuda") is True,
                "wrong GPU worker",
            )
        else:
            require(peer["cpu_async"] is False, "wrong CPU dispatch")
        if audit:
            require("times_ns" not in t, "unexpected timed audit")
        else:
            for side in SIDES:
                require(valid_block(t["times_ns"][side], repeats), "invalid timing")
                clocks = t["sm_mhz"][side]
                require(
                    len(clocks) == 2
                    and all(x is None or (gpu and x > 0) for x in clocks),
                    "wrong clock endpoints",
                )
        numerical(t, spec, repeats)
    short = all(t["matched"] for t in trials)
    long = all(t["trajectory_match"] for t in trials)
    expected = int(not short or (strict_exit and not long))
    require(
        report["matched"] is short
        and report["trajectory_match"] is long
        and type(status) is int
        and status == expected,
        "wrong exit or verdict",
    )
    timing = (
        "audit_only"
        if audit
        else "descriptive"
        if short and long
        else "numerical_mismatch"
    )
    require(report["timing"] == timing, "wrong timing status")


def derived(report):
    """Recompute only the summaries issued by panel.py, in their original order."""
    trials = report["trials"]
    combined = {
        k: {
            m: observed_max(t["memory"][k][m] for t in trials)
            for m in trials[0]["memory"][k]
        }
        for k in SIDES
    }
    counters = memory_evidence(
        {"peer": "jax", "pair_unit": "process"},
        {"backend": trials[0]["backend"], "memory": combined, "starts": trials},
    )
    if report["timing"] != "descriptive":
        require(
            "summary" not in report and "paired" not in report,
            "ineligible timing ratios",
        )
        for counter in counters:
            counter["paired_ratio"] = None
        return {"memory": counters}
    times = {k: [t["times_ns"][k] for t in trials] for k in SIDES}
    units = 32 * report["spec"]["shape"][0]
    return {
        "memory": counters,
        "summary": {k: summarize(t, units) for k, t in times.items()},
        "paired": {
            metric: {k: row[k] for k in ("ratios", "median_ratio")}
            for metric, row in compare_blocks(*times.values()).items()
        },
    }
