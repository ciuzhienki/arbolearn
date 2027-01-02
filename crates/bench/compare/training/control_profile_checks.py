"""Validate control workload transfers and eager Burn kernel counts."""

import json

from control_config import require_host_result, resident_input
from control_groups import check_residency, deferred_losses


def trace_header(log, *, jax=False):
    # Read the measured worker's setup, even when a separate Rust process
    # supplied the replay for JAX.
    keys = (
        ('"jax":', '"backend":', '"setup_ns":') if jax else ('"problem":', '"weights":')
    )
    with log.open(encoding="utf-8", errors="replace") as raw:
        for line in raw:
            if all(key in line for key in keys):
                header, _ = json.JSONDecoder().raw_decode(line[line.index("{") :])
                if jax:
                    version = header.get("jax")
                    if not isinstance(version, str) or not version.strip():
                        raise ValueError("missing JAX version in profiler log")
                    return header
                return require_host_result(header)
    name = "JAX" if jax else "Rust"
    raise ValueError(f"missing {name} worker setup in profiler log")


def payload(report, header, operation, repeat, *, cold=False):
    """Check f32 payload sizes and the minimum number of host reads."""
    require_host_result(header)
    data = header["problem"]
    spec = data["spec"]
    defer = check_residency(header)
    reads = repeat
    if operation == "infer":
        rows, outputs = header["host_head"]
        inputs = len(data["features"][0])
        upload = 0 if resident_input(spec["inference"]) else rows * inputs
        download = rows * outputs
    else:
        # The CUDA schedule imports one model and returns two models plus losses.
        upload = len(header["weights"]) if header["model_transfer"] else 0
        download = spec["steps"] + 2 * upload
        if spec.get("boundary") == "step":
            reads *= spec["steps"]
        elif "group_steps" in spec and not defer:
            reads *= spec["steps"] // spec["group_steps"]
    required = {"htod": 4 * repeat * upload, "dtoh": 4 * repeat * download}
    extra = {}
    for kind, total in required.items():
        transfer = report["transfers"].get(kind, {})
        actual = transfer.get("bytes", 0)
        if actual < total:
            raise ValueError(
                f"incomplete {kind} traffic, recorded {actual} of {total} required bytes"
            )
        # A deferred read can use one descriptor per group at a single
        # fence. The byte total and copy count alone cannot prove a wait.
        # Older summaries may contain only byte totals.
        minimum = reads if kind == "dtoh" else repeat
        if total and "calls" in transfer and transfer["calls"] < minimum:
            raise ValueError(f"expected at least {minimum} {kind} transfers")
        if not cold and kind == "htod" and not total and actual:
            raise ValueError(
                f"unexpected host upload of {actual} bytes in resident run"
            )
        extra[kind] = actual - total
    return {"required_bytes": required, "extra_bytes": extra}


def gemm_option(cli):
    cli.add_argument(
        "--gemm-symbol",
        type=str.strip,
        help="require one main kernel per product matching any comma-separated fragment (case-insensitive)",
    )


def product_matcher(symbol):
    # Count a kernel once even if its full name contains several fragments.
    names = [text.strip().casefold() for text in symbol.split(",")]
    if not all(names):
        raise ValueError("empty product symbol")
    return lambda name: any(text in name.casefold() for text in names)


def _live_counts(data):
    spec = data["spec"]
    if spec["method"] == "returns":
        return [0] * spec["steps"]
    n = spec["batch"]
    rows = data["samples"]
    if len(rows) != n * spec["steps"]:
        raise ValueError("incomplete replay in trace header")
    return [
        sum(r["discount"] != 0 for r in rows[i : i + n]) for i in range(0, len(rows), n)
    ]


def jax_successor_rows(record):
    """Infer successor input shapes for one fit, before XLA optimization.

    Double DQN shares one input between both branches. Kernel work and
    repeated requests are outside this count.
    """
    data = record["problem"]
    spec = data["spec"]
    live = _live_counts(data)
    inputs = live.copy()
    if spec["method"] != "returns":
        if not record.get("jax_compact", False):
            inputs = [spec["batch"]] * len(live)
        elif spec.get("boundary", "fit") != "step" and not record.get("jax_static"):
            # Even a fully unrolled scan takes a single, rectangular array.
            inputs = [max(live)] * len(live)
    return {
        "source": "inferred_from_replay_and_options",
        "live_by_step": live,
        "input_by_step": inputs,
        "live_per_fit": sum(live),
        "input_per_fit": sum(inputs),
        "padding_per_fit": sum(inputs) - sum(live),
    }


def _live_steps(data):
    return tuple(i for i, count in enumerate(_live_counts(data)) if count)


def live_batches(data):
    return len(_live_steps(data))


def rolling_groups(data):
    """Count launches for one complete fit in the rolling benchmark."""
    spec = data["spec"]
    defer = deferred_losses(spec)
    width = spec.get("group_steps", 0)
    if width <= 0 or spec["steps"] <= 0 or spec["steps"] % width:
        raise ValueError("invalid group width in rolling trace")
    # One schedule, twelve planes for parameters and Adam moments, then
    # three replay fields or six for a fit with bootstraps. Every group
    # uses one layout. Only the first group resets the four target tensors.
    slots = 13 + (6 if live_batches(data) else 3)
    groups = spec["steps"] // width
    # Later groups also preserve the previous loss when reads are deferred.
    refresh = (slots + 4 + 7) // 8 + (groups - 1) * ((slots + int(defer) + 7) // 8)
    return groups, refresh


def check_graphs(report, header, repeat, operation):
    """Validate the group barrier and refresh count in whole-graph mode."""
    data = header["problem"]
    groups, refresh = 1, 0
    if operation == "train" and data["spec"]["engine"] == "rolling":
        groups, refresh = rolling_groups(data)
    if report["graphs"]["calls"] != repeat * groups:
        raise ValueError("expected exactly one CUDA graph for each call or group")
    if report.get("external", {}).get("calls", 0) != repeat * refresh:
        raise ValueError("unexpected refresh count outside recorded groups")


def passes(data, operation, build=None):
    """Forward and backward counts for a single two-layer control request."""
    if operation == "infer":
        return 1, 0
    spec = data["spec"]
    train = spec["steps"]
    live = _live_steps(data)
    if spec["engine"] == "rolling" and live:
        # Closed rows have zero discount. The dense recording still runs
        # the target and, for Double DQN, the selector on every step.
        return train * (3 if spec["method"] == "double" else 2), train
    extra = len(live)
    joint = (
        build
        and build.get("joint_rows")
        and spec["engine"] == "graph"
        and spec["boundary"] == "fit"
    )
    if spec["method"] == "double" and not joint:
        extra += len(live)
        if build and build.get("reuse_synced_scores") and spec["boundary"] == "fit":
            # The target clock spans groups. Each group can prove equality
            # only after its own first target copy, including on closed rows.
            width = spec.get("group_steps", train)
            extra -= sum(i % width != 0 and i % spec["sync"] == 0 for i in live)
    return train + extra, train


def check_gemm(report, header, repeat, operation, symbol):
    """Only for eager Burn's two-layer control network, including replay.

    Choose a symbol that excludes repacking and split reductions.
    """
    spec = header["problem"]["spec"]
    if not header["build"].get("eager_cuda") or spec["engine"] == "schedule":
        raise ValueError("--gemm-symbol needs an eager CUDA backend")
    # Two weights and one hidden activation need gradients. Inputs do not.
    forwards, backwards = passes(header["problem"], operation, header["build"])
    products = 2 * forwards + 3 * backwards
    matches = product_matcher(symbol)
    count = sum(
        group["calls"]
        for name, group in report["kernel_breakdown"].items()
        if matches(name)
    )
    if count != products * repeat:
        raise ValueError(
            f"expected {products * repeat} products matching {symbol!r}, saw {count}"
        )
    return {"symbol": symbol, "calls": count}


def check_dispatch(report, header, repeat, operation="train"):
    """Check the kernels the eager f32 q_control path must actually run.

    Layouts and data types can still trigger a fallback at runtime.
    Compile hashes and vector widths may split one operation across symbols.
    """
    build, data = header["build"], header["problem"]
    spec = data["spec"]
    if spec["engine"] == "schedule":
        return {}
    if build.get("eager_cuda") is None and any(
        build.get(k)
        for k in ("cube_lt", "cube_linear", "cube_adam", "cube_root", "row_losses")
    ):
        raise ValueError("missing resolved CUDA backend for an accelerated build")
    if spec["engine"] == "rolling" and not all(
        build.get(k)
        for k in (
            "profile_rolling",
            "eager_cuda",
            "cube_adam",
            "cube_root",
            "row_losses",
        )
    ):
        raise ValueError("rolling requires its eager CUDA kernels")
    if not build.get("eager_cuda"):
        return {}
    expected = {}
    rolling = spec["engine"] == "rolling"
    if rolling and operation == "train":
        _, expected["refresh_kernel_"] = rolling_groups(data)
    if build.get("cube_linear"):
        forwards, backwards = passes(header["problem"], operation, header["build"])
        if build.get("cube_lt"):
            # The vendor epilogue replaces the hidden activation. cuBLASLt
            # may split that work across kernels. Require every forward to
            # take this path but keep checking the separate adjoints.
            expected["activation_"] = backwards
        elif build.get("activation_adjoint"):
            expected["activation_"] = forwards + backwards
        else:
            # Older binaries fuse the forward activation only.
            expected["bias_relu_"] = forwards
    steps = spec["steps"]
    if (
        operation == "train"
        and spec["engine"] == "gradient"
        and build.get("grouped_refresh")
    ):
        # The same refresh launch also saves the previous loss after
        # the first update in a gradient fit.
        expected["refresh_kernel_"] = steps
    if operation == "train" and build.get("row_losses"):
        expected["selected_huber_"] = steps
        if build.get("weighted_slope"):
            expected["weighted_slope_"] = steps if spec["batch"] > 1 else 0
    if operation == "train" and build.get("cube_adam"):
        # Two affine layers with a weight and a bias apiece.
        # A replay with its own optimizer can batch the four updates.
        grouped = spec["engine"] in ("graph", "rolling") and build.get("grouped_adam")
        if rolling and not (grouped and build.get("split_adam_kernels")):
            raise ValueError("rolling requires grouped Adam")
        expected["step_kernel_"] = steps if grouped else 4 * steps
        if build.get("split_adam_kernels"):
            # The total above includes both symbols. The subset also
            # rules out ordinary steps with the right aggregate count.
            expected["step_kernel_group_"] = steps if grouped else 0
        if build.get("checked_gradients"):
            expected["guard_"] = steps
    if operation == "train" and build.get("cube_root"):
        live = live_batches(data)
        expected["first_kernel_"] = steps if rolling and live else live
    counts = {}
    for prefix, calls in expected.items():
        count = sum(
            group["calls"]
            for name, group in report["kernel_breakdown"].items()
            if name.startswith(prefix)
        )
        if count != calls * repeat:
            raise ValueError(
                f"expected {calls * repeat} {prefix} launches, saw {count}. "
                "Check device dispatch and profiler symbol names"
            )
        counts[prefix] = count
    return counts
