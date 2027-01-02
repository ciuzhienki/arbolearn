"""Audit Othello Student timing and Nsight CSVs with the standard library.

python3 -BS export.py --profiles std58 ns58 --pairs std58 pa58 --verify-sqlite

Each option takes a label and a directory or JSON file. Repeat for other
builds. Add --write to replace the selected tables after validating the inputs.
Profile names follow ARM-LABEL-STEPS-GROUP-{node,graph}.json. Profiles cover
three complete fits by default. Timings come from independent paired runs.
"""

import argparse
import csv
import io
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPARE = HERE.parents[5] / "bench" / "compare"
sys.path[:0] = [str(COMPARE / "training"), str(COMPARE / "python" / "othello_fit")]

import check_student
import compare_student as student
import control_gaps as gaps
import control_profile_trace as trace

# These T4 symbols describe the observed kernels, not portable algorithm IDs.
# Match explicit names before GEMM. Winograd transforms and offset helpers
# get separate rows even when their names contain Wgrad.
FAMILIES = {
    "direct_conv": "^direct_conv2d_",
    "conv_transpose": "^conv_transpose2d_",
    "implicit_conv": "implicit_conv",
    "wgrad_alg0": "^wgrad_alg0_engine$",
    "wgrad_alg1": "^wgrad_alg1_engine$",
    "wgrad_grouped": "^wgrad2d_grouped_direct_kernel$",
    "dgrad": "^dgrad2d_alg1_1$",
    "winograd_forward": "^winogradForward",
    "winograd_wgrad": "^winogradWgrad",
    "winograd_tiles": "^generateWinogradTilesKernel$",
    "winograd": "_scudnn_winograd_",
    "scudnn_split_k": "_scudnn_.*_splitK_",
    "wgrad_offsets": "^computeWgrad(B|SplitK)OffsetsKernel$",
    "layout": "^nhwcToNchwKernel$",
    "scale": "^scalePackedTensor_kernel$",
    "matrix": "matmul|gemm|gemv",
    "split_k": "^splitKreduce_kernel",
    "transpose": "transpose",
    "copy": "^copy_kernel_",
    "slice": "^slice(_assign)?_kernel_",
    "col2im": "^col2im_kernel_",
    "refresh": "^refresh_kernel_",
    "activation": "^activation_[a-f0-9]+$",
}


def family(symbol):
    for kind, pattern in FAMILIES.items():
        if re.search(pattern, symbol, re.IGNORECASE):
            return kind
    return "other"


def kernels(report, fits):
    buckets = defaultdict(list)
    for symbol, data in report["kernel_breakdown"].items():
        buckets[family(symbol)].append((data["total_ms"], data["calls"], symbol))
    total = report["kernels"]["total_ms"]
    measured = math.fsum(ms for rows in buckets.values() for ms, _, _ in rows)
    if total <= 0 or round(measured * 1e6) != round(total * 1e6):
        raise ValueError("inconsistent kernel time")
    for kind, rows in sorted(buckets.items()):
        duration = math.fsum(ms for ms, _, _ in rows)
        top_ms, top_calls, top = max(rows)
        yield {
            "family": kind,
            "symbols": len(rows),
            "calls": sum(n for _, n, _ in rows),
            "total_ms": round(duration, 6),
            "ms_per_fit": round(duration / fits, 6),
            "kernel_pct": round(100 * duration / total, 3),
            "top_ms": top_ms,
            "top_calls": top_calls,
            "top_symbol": top,
        }


def transfers(report):
    memory = report["driver_memory"] or {}
    row = {}
    for kind in ("device", "pinned"):
        pool = memory.get(kind, {})
        for key in ("peak_bytes", "allocated_bytes"):
            row[f"{kind}_{key}"] = pool.get(key) if pool.get("complete") else None
    moves = report["transfers"]
    kinds = ("htod", "dtod", "dtoh", "memset")
    if moves.keys() - set(kinds):
        raise ValueError("unknown copy direction")
    for kind in kinds:
        for key in ("calls", "bytes", "ns"):
            row[f"{kind}_{key}"] = moves[kind][key] if kind in moves else 0
    return row


def profile(report, arm, steps, group, mode, fits):
    if min(steps, group, fits) < 1 or steps % group:
        raise ValueError("invalid fit dimensions")
    groups = steps // group
    api = gaps.api_summary(report, None)
    if api["dtoh_bytes"] != 4 * steps * fits:
        raise ValueError("expected one float32 loss per update")
    if arm == "rust" and api["graph_launches"] != groups * fits:
        raise ValueError("expected one Rust graph launch per group")

    def calls(pattern):
        return sum(
            v["calls"] for k, v in report["api"].items() if re.search(pattern, k)
        )

    # Driver/runtime API invocations can include capture and helper work.
    # A stream waiting on an event need not block the host.
    graph_calls = calls("GraphLaunch")
    kernel_calls = calls("LaunchKernel|LaunchCooperative")
    if graph_calls + kernel_calls != api["launch_calls"]:
        raise ValueError("inconsistent launch calls")
    event = (report["synchronization"] or {}).get("event", {})
    row = {
        "fits": fits,
        "groups_per_fit": groups,
        "span_ms": api["span_ms"],
        "api_ms": api["api_ms"],
        "api_gaps_ms": api["api_gaps_ms"],
        "api_kernel_launch": kernel_calls,
        "api_graph_launch": graph_calls,
        "api_capture": calls("StreamBeginCapture"),
        "api_set_params": calls("GraphExecNodeSetParams"),
        "api_callbacks": report["api_groups"]["host_callback"]["calls"],
        "api_sync": calls("Synchronize"),
        "api_context_sync": calls("CtxSynchronize"),
        "api_event_sync": api["event_sync"],
        "api_stream_wait": calls("StreamWaitEvent|WaitValue"),
        "api_alloc": api["allocation_calls"],
        "cupti_event_ms": event.get("total_ms"),
    }
    if mode == "graph":
        graph = gaps.envelopes(report)
        if graph["graph_intervals"] != row["api_graph_launch"]:
            raise ValueError("missing graph intervals")
        return row | graph, []
    if "graphs" in report:
        raise ValueError("expected node activity")
    node = gaps.activity(report, lambda s: family(s) == "matrix")
    del node["gemm"]
    if node["graph_kernels"] is not None:
        node["outside_kernels"] = node["kernels"] - node["graph_kernels"]
    for kind in ("memcpy", "memset"):
        node[f"graph_{kind}"] = (report["graph_nodes"] or {}).get(kind, {}).get("calls")
    node["kernel_ms"] = report["kernels"]["total_ms"]
    families = list(kernels(report, fits))
    node["refresh_ms"] = sum(
        v["total_ms"] for v in families if v["family"] == "refresh"
    )
    return row | node, families


def interval(run):
    ns = run["clock_interval_ns"]
    if ns == student.POLL_NS:
        if run.get("clock_rule") != student.clock_rule():
            raise ValueError("unexpected clock rule")
    elif ns != student.INTERVAL_NS or "clock_rule" in run:
        raise ValueError("unexpected sampling interval")
    return ns


def check_clock(arm, ns):
    clock = arm["clocks"]
    if "samples" in clock:
        if student.clock_window(clock["samples"], arm) != clock:
            raise ValueError("invalid clock coverage")
        sampling = student.clock_sampling(clock)
        if ns == student.POLL_NS and arm.get("clock_sampling") != sampling:
            raise ValueError("inconsistent clock sampling")
        return sampling
    # Only legacy reports discard the samples of failed windows.
    issues, gap = clock["issues"], clock["max_gap_ns"]
    if ns != student.INTERVAL_NS or clock["covered"] or not issues:
        raise ValueError("missing clock samples")
    if (gap is not None and gap > student.MAX_GAP_NS) != ("long_gap" in issues):
        raise ValueError("inconsistent clock issues")
    if not {"clock_discontinuity", "no_samples"}.intersection(issues):
        too_few = clock["inside"] < student.clock_rule()["min_inside"]
        if too_few != ("too_few_inside" in issues):
            raise ValueError("inconsistent interior clock count")
    return {}


def file_check(pair):
    # The workers discarded device and inode numbers after comparing them.
    # Check the saved verdict and the public subset of the mapping names.
    if "cuda_files" not in pair:
        return {}
    audit = pair["cuda_files"]
    fields = ("shared", "different", "duplicates")
    for key in fields:
        if audit[key] != sorted(set(audit[key])):
            raise ValueError("invalid CUDA library list")
    shared, different, duplicates = (set(audit[key]) for key in fields)
    matched = "cuda" in shared and not different and not duplicates
    if audit["matched"] is not matched or not different <= shared:
        raise ValueError("inconsistent CUDA file check")
    images = [a["memory"]["cuda"] or {} for a in pair["arms"].values()]
    both = set.intersection(*(set(image) for image in images))
    repeated = {k for image in images for k, v in image.items() if len(v) > 1}
    for names, expected in ((shared, both), (duplicates, repeated)):
        if {k for k in names if not k.startswith("cudnn_")} != expected:
            raise ValueError("inconsistent CUDA mappings")
    return {"files_matched": matched} | {
        f"cuda_{k}": "|".join(audit[k]) for k in fields
    }


def fingerprints(arms):
    if not any("f32_sha256" in arm for arm in arms):
        return {}
    for arm in arms:
        check_student.verify_digests(arm)
    return {
        k: "|".join(sorted({a["f32_sha256"][k] for a in arms}))
        for k in ("losses", "final")
    }


def block(pair, index, ns):
    arms = pair["arms"]
    saved = pair["clock_spread"]
    spread = student.paired_clock(arms)
    if spread != saved and (None in (saved, spread) or not math.isclose(saved, spread)):
        raise ValueError("inconsistent paired clocks")
    if ns == student.POLL_NS and pair.get("clock_issues") != student.clock_issues(
        arms, saved
    ):
        raise ValueError("inconsistent paired clock issues")
    row = {
        "pair": index,
        "first_arm": pair["order"][0],
        "clock_spread": saved,
        "clock_check": "uncovered"
        if saved is None
        else "within_5pct"
        if saved <= student.MAX_SPREAD
        else "over_5pct",
    }
    for name in student.NAMES:
        arm = arms[name]
        clock = arm["clocks"]
        sampling = check_clock(arm, ns)
        row[f"{name}_issues"] = "|".join(clock["issues"])
        rates = [s["sm_mhz"] for s in clock["samples"]] if clock["covered"] else []
        row[f"{name}_min_mhz"] = min(rates, default=None)
        row[f"{name}_max_mhz"] = max(rates, default=None)
        row[f"{name}_max_gap_ns"] = clock["max_gap_ns"]
        for field in ("max_interval_ns", "max_read_ns"):
            row[f"{name}_{field}"] = sampling.get(field)
        repeat = arm["repeat_loss_max_spread"]
        if not math.isfinite(repeat) or repeat < 0:
            raise ValueError("invalid repeat loss difference")
        row[f"{name}_repeat_loss_max_spread"] = repeat
    # Final parameter arrays are absent from the compact reports. All losses
    # from the last timed fit remain available for an independent comparison.
    rust, jax = arms["rust"]["losses"], arms["jax"]["losses"]
    steps = arms["rust"]["steps"]
    if len(rust) != steps or len(jax) != steps:
        raise ValueError("incomplete loss history")
    checked = check_student.loss_error(rust, jax, 0)
    if checked != pair["accuracy"]["losses"]:
        raise ValueError("inconsistent loss history")
    row["max_loss_step"] = checked["max_step"]
    for field in ("first", "losses", "final"):
        row[f"{field}_max_abs"] = pair["accuracy"][field]["max_abs"]
    if "program_sha256" in pair:
        # Setup includes graph capture. JAX compiles during the first fit.
        for name, arm in sorted(arms.items()):
            for field in ("load_ns", "setup_ns", "capture_ns", "first_fit_ns"):
                row[f"{name}_{field}"] = arm[field]
    return row | file_check(pair)


def program_settings(run, pairs):
    flag = "deterministic_ops_requested"
    if flag not in run and all(
        flag not in p and "program_sha256" not in p for p in pairs
    ):
        return {}
    requested = run.get(flag)
    if type(requested) is not bool or any(
        p.get("program_sha256") != run["program_sha256"] or p.get(flag) is not requested
        for p in pairs
    ):
        raise ValueError("inconsistent student executable or XLA settings")
    return {flag: requested}


def worker_order(seed, count):
    names = list(student.NAMES)
    expected = [names, names[::-1]] * (count // 2)
    random.Random(seed).shuffle(expected)
    return expected


def paired(data):
    pairs, run = data["pairs"], data["run"]
    stats = student.summary(pairs)
    # A finite paired interval is a tuple in Python and an array in the archive.
    same = json.dumps(stats, sort_keys=True, allow_nan=False) == json.dumps(
        data["summary"], sort_keys=True, allow_nan=False
    )
    order = worker_order(run["seed"], len(pairs))
    if not same or run["order"] != order or [p["order"] for p in pairs] != order:
        raise ValueError("inconsistent paired summary or order")
    ref = pairs[0]["arms"]["rust"]
    ns = interval(run)
    keys = "steps group_steps batch width blocks separate_values augmentation repeats warmup_ms"
    row = {k: ref[k] for k in keys.split()}
    digest = run["record_sha256"]
    if ref["record_sha256"] != digest or any(
        p["accuracy"]["record_sha256"] != digest for p in pairs
    ):
        raise ValueError("different input records")
    detail = [block(p, i, ns) for i, p in enumerate(pairs, 1)]
    spreads = [b["clock_spread"] for b in detail if b["clock_spread"] is not None]
    issues = Counter(
        issue
        for p in pairs
        for issue in student.clock_issues(p["arms"], p["clock_spread"])
    )
    row.update(
        seed=run["seed"],
        clock_interval_ns=ns,
        pairs=len(pairs),
        first_arms="".join(b["first_arm"][0].upper() for b in detail),
        covered_pairs=len(spreads),
        within_5pct=sum(v <= student.MAX_SPREAD for v in spreads),
        max_spread_pct=round(max(spreads) * 100, 4) if spreads else None,
        clock_matched=stats["clock_matched"],
        clock_issue_counts="|".join(f"{k}={v}" for k, v in sorted(issues.items())),
    )
    quality = [p["quality"] for p in pairs]
    (row["holdout"],) = {q["holdout"] for q in quality}
    row["max_disagreements"] = max(q["pairs"][0]["disagreements"] for q in quality)
    for key in ("rust", "jax"):
        arms = [p["arms"][key] for p in pairs]
        row[f"{key}_missed_pairs"] = "|".join(
            str(b["pair"]) for b in detail if b[f"{key}_issues"]
        )
        row[f"{key}_repeat_loss_max_spread"] = max(
            a["repeat_loss_max_spread"] for a in arms
        )
        histories = zip(*(a["losses"] for a in arms), strict=True)
        row[f"{key}_last_fit_loss_range"] = max(max(x) - min(x) for x in histories)
        for metric in ("median", "p95"):
            row[f"{key}_{metric}_ms"] = round(stats[key][metric + "_us"] / 1000, 7)
        for metric in ("peak_mib", "gpu_resident_mib"):
            row[f"{key}_max_{metric}"] = max(a["memory"][metric] for a in arms)
        row[f"{key}_min_optimal"] = min(q["arms"][key]["optimal"] for q in quality)
    for field in ("first", "losses", "final"):
        row[f"{field}_max_abs"] = max(p["accuracy"][field]["max_abs"] for p in pairs)
    row.update({k: run[k] for k in ("program_sha256", "record_sha256")})
    row.update(program_settings(run, pairs))
    if "accuracy" in stats:
        for field, error in stats["accuracy"].items():
            row[f"{field}_relative_l2"] = error["relative_l2"]
        grades = stats["quality"]
        row["max_unequal_score_disagreements"] = grades[
            "max_unequal_score_disagreements"
        ]
        for name in student.NAMES:
            for field in ("max_mean_regret", "max_value_mae"):
                row[f"{name}_{field}"] = grades[name][field]
    # Keep the original schema when exporting only older measurements.
    if "files_matched" in stats:
        row["files_matched"] = stats["files_matched"]
        for metric in ("median", "p95"):
            result = stats["paired"][metric]
            row[f"{metric}_ratio"] = result["median_ratio"]
            for b, ratio in zip(detail, result["ratios"], strict=True):
                b[f"{metric}_ratio"] = ratio
    for name in student.NAMES:
        for k, value in fingerprints([p["arms"][name] for p in pairs]).items():
            row[f"{name}_{k}_sha256"] = value
    return row, detail


def sources(entries):
    def read(path):
        return json.loads(path.read_bytes(), object_pairs_hook=check_student._unique)

    for label, source in entries:
        path = Path(source)
        if (path / "run.json").is_file():
            run = read(path / "run.json")
            pairs = [read(path / f"pair-{i}.json") for i in range(len(run["order"]))]
            data = {"run": run, "summary": read(path / "summary.json"), "pairs": pairs}
            yield label, path, data
            continue
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"no JSON in {path}")
        for file in files:
            yield label, file, read(file)


def tables(args):
    rows = defaultdict(list)
    seen = set()
    for label, path, report in sources(args.profiles):
        match = re.fullmatch(
            r"(rust|jx|jax)-.+-([0-9]+)-([0-9]+)-(node|graph)", path.stem
        )
        if not match:
            raise ValueError(f"invalid profile name {path.name}")
        engine, steps, group, mode = match.groups()
        arm = "rust" if engine == "rust" else "jax"
        key = {
            "label": label,
            "steps": int(steps),
            "group_steps": int(group),
            "arm": arm,
            "trace": mode,
        }
        if tuple(key.values()) in seen:
            raise ValueError(f"duplicate profile {key}")
        seen.add(tuple(key.values()))
        if args.verify_sqlite:
            raw = trace.summarize_trace(
                path.with_suffix(".sqlite"), whole_graph=mode == "graph"
            )
            if raw != report:
                raise ValueError(f"SQLite mismatch for {path.name}")
        result, detail = profile(report, arm, int(steps), int(group), mode, args.fits)
        rows["profiles"].append(key | result)
        rows["transfers"].append(key | transfers(report))
        rows["kernels"].extend(key | v for v in detail)
    for label, _, data in sources(args.pairs):
        result, blocks = paired(data)
        key = (label, result["steps"], result["group_steps"])
        if key in seen:
            raise ValueError(f"duplicate pair set {key}")
        seen.add(key)
        rows["pairs"].append({"label": label} | result)
        prefix = {
            "label": label,
            "steps": result["steps"],
            "group_steps": result["group_steps"],
        }
        rows["blocks"].extend(prefix | b for b in blocks)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("--profiles", "--pairs"):
        cli.add_argument(
            name, action="append", nargs=2, metavar=("LABEL", "PATH"), default=[]
        )
    cli.add_argument("--fits", type=int, default=3)
    cli.add_argument("--verify-sqlite", action="store_true")
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--out", type=Path, default=HERE)
    args = cli.parse_args()
    if not (args.profiles or args.pairs):
        cli.error("supply profiles or paired runs")
    for name, rows in tables(args).items():
        if not rows:
            continue
        fields = dict.fromkeys(k for row in rows for k in row)
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = args.out / f"{name}.csv"
        if args.write:
            path.write_text(out.getvalue(), encoding="utf-8")
        elif path.read_bytes() != out.getvalue().encode():
            cli.error(f"stale {path.name}")


if __name__ == "__main__":
    main()
