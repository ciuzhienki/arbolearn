"""Replay pair_native reports and optional Rust Student Nsight captures.

Use --profiles LABEL DIR for each build with rust-LABEL-STEPS-GROUP-node.sqlite.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "docs/performance/burn/updates/continuous/residual"))

import export as archive
import pair_native as native
from _regression.paired import apply_holm
from _timing import p95
from pair_native import NAMES, check

FIELDS = ("first_step_loss", "first", "losses", "final")


def require(ok, what):
    if not ok:
        raise ValueError(f"inconsistent {what}")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def spread(values):
    xs = list(values)
    if not xs or None in xs:
        return None
    return [min(xs), median(xs), max(xs)]


def setup_plus_first(arm):
    return arm["setup_ns"] + arm["first_fit_ns"]


def relative_mad(times):
    center = median(times)
    return 100 * median(abs(t - center) for t in times) / center


def check_arm(arm, ns, work):
    require(check.metadata(arm, "Student") == work, "workload")
    check.verify_digests(arm)
    hashes = arm["f32_sha256"]
    require(
        set(hashes) == set(FIELDS) and all(map(check._sha256, hashes.values())),
        "digests",
    )
    loss = arm["first_step_loss"]
    require(check._number(loss) and min(loss, *arm["losses"]) >= 0, "student loss")
    require(abs(loss - arm["losses"][0]) <= 2e-5 * (1 + abs(loss)), "first update")
    require(check.f32_digest([loss]) == hashes["first_step_loss"], "first loss hash")
    memory = arm["memory"]
    # The process file system can be unavailable. A library with no mapped objects cannot count as a shared CUDA file simply because its name is present.
    images = memory["cuda"]
    require(
        images is None
        or (
            isinstance(images, dict)
            and all(
                isinstance(files, list)
                and files
                and all(isinstance(f, str) and f for f in files)
                for files in images.values()
            )
        ),
        "CUDA mappings",
    )
    return archive.check_clock(arm, ns)


def check_weight_error(error, count):
    # The archive retains only two weights and scalar error statistics.
    require(
        all(
            type(error[k]) is int and 0 <= error[k] < count
            for k in ("first_index", "max_index")
        ),
        "weight indices",
    )
    x, y = error["base"], error["candidate"]
    require(
        check._number(x)
        and check._number(y)
        and check.f32_digest([x]) != check.f32_digest([y])
        and abs(x - y) <= error["max_abs"] < math.inf
        and 0 <= error["relative_l2"] < math.inf,
        "weight error",
    )


def block(pair, ns, work):
    arms = pair["arms"]
    require(set(arms) == set(NAMES), "worker names")
    require(isinstance(pair.get("cuda_files"), dict), "CUDA audit")
    windows = {}
    for name in pair["order"]:
        a = arms[name]
        sampling = check_arm(a, ns, work)
        window = a["clocks"]
        mhz = (s["sm_mhz"] for s in window.get("samples", ()))
        windows[name] = {
            "mhz": spread(mhz) if window["covered"] else None,
            "max_gap_ns": window["max_gap_ns"],
            "max_read_ns": sampling.get("max_read_ns"),
            "max_interval_ns": sampling.get("max_interval_ns"),
            "median_ms": median(a["times_ns"]) / 1e6,
            "p95_ms": p95(a["times_ns"]) / 1e6,
        }
    gap, issues = native.clock_result(arms, pair["order"])
    require(gap == pair["clock_spread"] and issues == pair["clock_issues"], "SM window")
    left, right = (arms[n] for n in NAMES)
    diff = {k for k in FIELDS if left["f32_sha256"][k] != right["f32_sha256"][k]}
    errors = pair["mismatches"]
    require(
        diff == errors.keys() and pair["bitwise_equal"] is (not diff), "bitwise verdict"
    )
    for k in diff & {"first_step_loss", "losses"}:
        x, y = left[k], right[k]
        if k == "first_step_loss":
            x, y = [x], [y]
        require(canonical(native.mismatch(x, y)) == canonical(errors[k]), "loss error")
    for k in diff & {"first", "final"}:
        check_weight_error(errors[k], check._parameter_count(work))
    q = pair["quality"]
    (moves,) = q["pairs"]
    require((moves["left"], moves["right"]) == NAMES, "quality order")
    grades, holdout = q["arms"], q["holdout"]
    require(
        type(holdout) is int and holdout > 0 and grades.keys() == set(NAMES), "holdout"
    )
    for grade in grades.values():
        require(
            type(grade["optimal"]) is int
            and 0 <= grade["optimal"] <= holdout
            and grade["optimal"] / holdout == grade["optimal_rate"]
            and 0 <= grade["regret"] <= 2 * holdout
            and 0 <= grade["value_mae"] <= 2
            and grade["regret"] / holdout == grade["mean_regret"],
            "quality metrics",
        )
    require(
        all(
            type(moves[k]) is int and moves[k] >= 0
            for k in ("left_better", "right_better", "equal_score_disagreements")
        )
        and moves["left_better"]
        + moves["right_better"]
        + moves["equal_score_disagreements"]
        == moves["disagreements"]
        <= holdout
        and moves["disagreements"] / holdout == moves["disagreement_rate"],
        "holdout disagreements",
    )
    return {
        "first": pair["order"][0],
        "setup_plus_first_ratio": setup_plus_first(right) / setup_plus_first(left),
        "arms": windows,
        "clock_spread": gap,
        "clock_issues": issues,
        "files_matched": archive.file_check(pair)["files_matched"],
        "mismatches": errors,
        "disagreements": moves["disagreements"],
        "same_quality": not moves["disagreements"]
        and grades["base"] == grades["candidate"],
    }


def worker(name, pairs, stats):
    rows = [p["arms"][name] for p in pairs]
    grades = [p["quality"]["arms"][name] for p in pairs]
    blocks = stats["blocks_ns"]
    phases = ("load_ns", "shared_setup_ns", "capture_ns", "setup_ns", "first_fit_ns")
    memory = ("gpu_resident_mib", "peak_mib", "resident_mib")
    hashes = {k: sorted({r["f32_sha256"][k] for r in rows}) for k in FIELDS}
    return {
        "fits": sum(map(len, blocks)),
        "median_ms": stats["median_us"] / 1000,
        "p95_ms": stats["p95_us"] / 1000,
        "pooled_p95": stats["pooled_p95"],
        "max_ms": max(map(max, blocks)) / 1e6,
        "updates_per_second": stats["per_second"],
        "block_median_ms": spread(median(b) / 1e6 for b in blocks),
        "block_p95_ms": spread(p95(b) / 1e6 for b in blocks),
        "within_block_mad_pct": spread(map(relative_mad, blocks)),
        "setup_plus_first_ms": spread(setup_plus_first(r) / 1e6 for r in rows),
        "phases_ms": {k[:-3]: spread(r[k] / 1e6 for r in rows) for k in phases},
        "warmups": spread(r["warmups"] for r in rows),
        **{k: spread(r["memory"][k] for r in rows) for k in memory},
        "f32_sha256": hashes,
        "first_matches_group": all(
            check.f32_digest(r["losses"][:1]) == r["f32_sha256"]["first_step_loss"]
            for r in rows
        ),
        "max_repeat_loss_spread": max(r["repeat_loss_max_spread"] for r in rows),
        "first_loss": spread(r["first_step_loss"] for r in rows),
        "last_loss": spread(r["losses"][-1] for r in rows),
        "optimal": spread(g["optimal"] for g in grades),
        "mean_regret": spread(g["mean_regret"] for g in grades),
        "value_mae": spread(g["value_mae"] for g in grades),
    }


def ratios(row, blocks):
    samples = list(zip(row["ratios"], blocks, strict=True))
    matched = spread(r for r, b in samples if not b["clock_issues"])
    row.update(
        all_pairs=spread(row["ratios"]),
        clock_only=matched,
        clock_selection_shift_pct=100 * (matched[1] / row["median_ratio"] - 1)
        if matched
        else None,
        by_first={n: spread(r for r, b in samples if b["first"] == n) for n in NAMES},
        faster_pairs=sum(r < 1 for r, b in samples),
    )


def analyze(data):
    try:
        return _analyze(data)
    except KeyError as exc:
        raise ValueError(f"missing native report field {exc}") from exc


def _analyze(data):
    run, pairs = data["run"], data["pairs"]
    order = native.schedule(run["seed"], len(pairs))
    require(order == run["order"] == [p["order"] for p in pairs], "order")
    ids = run["program_sha256"]
    require(
        set(ids) == set(NAMES) and all(map(check._sha256, ids.values())), "binaries"
    )
    work = check.metadata(pairs[0]["arms"]["base"], "Student")
    require(work["record_sha256"] == run["record_sha256"], "record")
    ns = archive.interval(run)
    blocks = [block(p, ns, work) for p in pairs]
    stats = native.summary(pairs, work["steps"])
    require(canonical(stats) == canonical(data["summary"]), "timing summary")
    for row in stats["paired"].values():
        ratios(row, blocks)
    (holdout,) = {p["quality"]["holdout"] for p in pairs}
    clock_first = Counter(b["first"] for b in blocks if not b["clock_issues"])
    return {
        "run": run,
        "workload": work,
        "holdout": holdout,
        "pairs": len(pairs),
        "clock_pass": sum(clock_first.values()),
        "clock_pass_by_first": clock_first,
        "clock_issues": Counter(i for b in blocks for i in b["clock_issues"]),
        "file_pass": sum(b["files_matched"] for b in blocks),
        "exact_pairs": sum(not b["mismatches"] for b in blocks),
        "quality_equal_pairs": sum(b["same_quality"] for b in blocks),
        "repeatable": stats["repeatable"],
        "diagnostic_only": stats["diagnostic_only"],
        "workers": {n: worker(n, pairs, stats[n]) for n in NAMES},
        "paired": stats["paired"],
        "setup_plus_first_ratio": spread(b["setup_plus_first_ratio"] for b in blocks),
        "blocks": blocks,
    }


def profiles(label, source, fits):
    path = Path(source)
    files = list(path.iterdir()) if path.is_dir() else [path]
    found = {}
    for entry in sorted(files):
        if entry.suffix not in (".sqlite", ".json") or entry.name.startswith(
            ("jx-", "jax-")
        ):
            continue
        stem = entry.stem.removeprefix("rust-")
        m = re.fullmatch(r"(.+)-(\d+)-(\d+)-(node|graph)", stem)
        if m:
            found.setdefault(m[1], {})[entry.stem] = (m, entry)
    require(found, f"Rust profile names in {source}")
    build = next(iter(found)) if len(found) == 1 else label
    if build not in found:
        choices = ", ".join(sorted(found))
        raise ValueError(
            f"ambiguous profile label {label!r} in {source}. Use {choices}"
        )
    for stem, (match, entry) in found[build].items():
        files = {
            ext: entry.with_suffix(ext)
            for ext in (".json", ".sqlite")
            if entry.with_suffix(ext).is_file()
        }
        require(entry.is_file(), f"profile {entry}")
        steps, group = int(match[2]), int(match[3])
        mode = match[4]
        report = None
        if ".json" in files:
            report = json.loads(
                files[".json"].read_bytes(), object_pairs_hook=check._unique
            )
        if ".sqlite" in files:
            raw = archive.trace.summarize_trace(
                files[".sqlite"], whole_graph=mode == "graph"
            )
            require(report is None or report == raw, f"SQLite evidence {stem}")
            report = raw
        activity, kernels = archive.profile(report, "rust", steps, group, mode, fits)
        yield {
            "name": stem,
            "file_label": build,
            "steps": steps,
            "group": group,
            "mode": mode,
            "sqlite_checked": ".sqlite" in files,
            "totals": activity | archive.transfers(report),
            "ms_per_fit": {
                k[:-3]: v / fits
                for k, v in activity.items()
                if k.endswith("_ms") and v is not None
            },
            "kernels": {k["family"]: [k["calls"], k["ms_per_fit"]] for k in kernels},
            "other_symbols": {
                k: [v["calls"], v["total_ms"] / fits]
                for k, v in report.get("kernel_breakdown", {}).items()
                if archive.family(k) == "other"
            },
        }


def family(cases):
    if not cases:
        return None
    apply_holm(cases)
    count = sum(len(c["paired"]) for c in cases.values())
    for case in cases.values():
        if case["diagnostic_only"]:
            for metric in case["paired"].values():
                metric["regression"] = metric["slower"] = None
    floor = 2.0 ** -max(c["pairs"] for c in cases.values())
    return {
        "comparisons": count,
        "minimum_pairs_for_finite_family_interval": (40 * count - 1).bit_length(),
        "holm_first_cutoff": 0.05 / count,
        "lowest_possible_raw_p": floor,
        "holm_rejection_possible_at_these_counts": floor <= 0.05 / count,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", nargs="*", type=Path)
    cli.add_argument(
        "--profiles",
        nargs=2,
        action="append",
        default=[],
        metavar=("LABEL", "DIR"),
        help="Use the exact filename label if a directory contains multiple builds.",
    )
    cli.add_argument("--fits", type=int, default=3)
    args = cli.parse_args()
    if not (args.reports or args.profiles) or args.fits < 1:
        cli.error("supply reports or profiles and use a positive fit count")
    cases = {}
    for _, path, data in archive.sources(("", p) for p in args.reports):
        require(path.stem not in cases, f"duplicate report {path.stem}")
        cases[path.stem] = analyze(data)
    limits = family(cases)
    captures, seen = {}, set()
    for label, source in args.profiles:
        rows = captures.setdefault(label, [])
        for row in profiles(label, source, args.fits):
            if rows and rows[0]["file_label"] != row["file_label"]:
                cli.error(f"profile label {label!r} refers to multiple builds")
            path = Path(source)
            root = path if path.is_dir() else path.parent
            key = root.resolve() / row["name"]
            if key in seen:
                cli.error(f"repeated profile {key.name}")
            seen.add(key)
            rows.append(row)
    notes = [
        "Ratios are candidate/base. Each process pair supplies one observation for each metric.",
        "Range triples give minimum, median and maximum. MAD uses the worker median.",
        "Setup includes capture. Setup plus first excludes loading, process startup and warmup.",
        "GPU resident samples follow the last fit. Host peaks cover the live worker until that sample.",
        "Clock subsets are descriptive. The shift compares the matched median ratio to all pairs.",
        "One-sided Holm tests for a slowdown cover both metrics and every input report.",
        "Two-sided sign intervals need independent pairs. Null means insufficient coverage.",
        "Diagnostic runs keep every block. Their tests cannot support a timing claim.",
        "Only loss hashes can be recomputed. Weight hashes and holdout grades come from the driver.",
        "Unpaired profiles have no build hashes or independent SM samples. Profiling can change timing.",
        "Kernel rows give device executions and ms per fit. Driver counts exclude activity inside pools.",
    ]
    print(
        json.dumps(
            {"notes": notes, "family": limits, "runs": cases, "profiles": captures},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
