"""Export and audit paired Burn policy fits with the standard library.

Pass both JSON files to --source to check the clock samples. Add --write to export the CSV files.
Without --source, audit the CSV files alone.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[5] / "bench" / "compare" / "cubecl"))

import gradient_clocks as sampler

CASES = (
    ("mlp", 32, 64, False),
    ("mlp", 17, 31, True),
    ("residual", 17, 4, True),
    ("mlp", 1, 7, False),
)
ID = ("model", "rows", "width", "separate", "group_steps")
FEATURES = "profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling"
BLOCK = (
    *ID,
    "steps",
    "rate",
    "loss_reads",
    "round",
    "order",
    "recorded",
    "warmups",
    *sampler.FIT_SETUP,
    "setup_ns",
    *sampler.FIT_ERRORS,
    "start_unix_ns",
    "end_unix_ns",
)
CLOCK = (
    "before_index",
    "after_index",
    "inside",
    "sm_mhz_before",
    "sm_mhz_after",
    "sm_mhz_min",
    "sm_mhz_max",
    "max_gap_ns",
    "covered",
)
SCOPES = ("all", "covered", "within_5pct")
ARMS = ("eager", "recorded")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def decode(data):
    return list(csv.DictReader(io.StringIO(data.decode()), strict=True))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, allow_nan=False, sort_keys=True)


def fields(row, keys):
    return {k: row[k] for k in keys}


def key(row):
    return tuple(row[k] for k in ID)


def archive(raw, summary, warmup):
    report = json.loads(raw)
    rows = report["results"]
    samples = report["samples"]
    period = report["interval_ns"]
    status = report["returncode"]
    require(
        type(status) is int and status == 0 and report["malformed"] == [],
        "failed command",
    )
    measured = sampler.analyze(rows, samples, period)
    require(
        canonical(fields(report, measured)) == canonical(measured),
        "clock source mismatch",
    )
    require(
        canonical(sampler.fit_summary(report)) == canonical(json.loads(summary)),
        "fit summary mismatch",
    )
    command = report["command"]
    require(
        {
            "--test-threads=1",
            "--ignored",
            "--nocapture",
            "measure_grouped_supervised_fits",
            "--release",
            "--locked",
        }
        <= set(command),
        "unexpected test command",
    )
    warmup = rows[0].get("warmup_ms") if warmup is None else warmup
    require(sampler.positive(warmup), "provide --warmup-ms for legacy measurements")
    mode = {"interleaved": True} if rows[0].get("interleaved") else {}
    blocks = []
    for row in rows:
        require(
            row["operation"] == "fit"
            and ("warmup_ms" in row) == ("warmup_ms" in rows[0])
            and row.get("warmup_ms", warmup) == warmup,
            "inconsistent fit protocol",
        )
        c = row["clocks"]
        first, last = c["before_index"], c["after_index"]
        span = (
            samples[first : last + 1 if last is not None else None]
            if measured["clock_consistent"]
            else []
        )
        blocks.append(
            {
                **mode,
                **fields(row, BLOCK),
                **fields(c, CLOCK),
                "missing_mhz": sum(sampler.mhz(s) is None for s in span),
                "issues": "|".join(c["issues"]),
                "times_ns": " ".join(map(str, row["times_ns"])),
            }
        )
    data = encode(blocks)
    run = {
        **mode,
        "warmup_ms": warmup,
        "warmup_source": "row" if "warmup_ms" in rows[0] else "protocol",
        "interval_ns": period,
        "samples": len(samples),
        "consistent": measured["clock_consistent"],
        "features": command[command.index("--features") + 1],
        "fits_sha256": digest(raw),
        "summary_sha256": digest(summary),
        "blocks_sha256": digest(data),
    }
    return {"run": encode([run]), "blocks": data}


def number(value):
    return json.loads(value.lower()) if value else None


def coverage(clock, missing, samples, stable, rule):
    """Audit the retained sampling evidence for one timed block."""
    issues = []
    start, end = clock["before_index"], clock["after_index"]
    inside = clock["inside"]
    gap = clock["max_gap_ns"]
    left, right, low, high = (
        clock["sm_mhz_" + k] for k in ("before", "after", "min", "max")
    )
    if not stable:
        issues.append("clock_discontinuity" if samples else "no_samples")
        require(
            not (inside or missing)
            and all(x is None for x in (start, end, gap, left, right, low, high)),
            "clock values without coverage",
        )
    else:
        require(
            all(i is None or type(i) is int and 0 <= i < samples for i in (start, end)),
            "invalid bracket index",
        )
        span = (end + 1 if end is not None else samples) - (start or 0)
        valid = span - missing
        require(
            0 <= missing <= span and type(inside) is int and 0 <= inside <= valid,
            "invalid read count",
        )
        require(
            all(x is None or sampler.positive(x) for x in (left, right, low, high)),
            "invalid clock",
        )
        if inside:
            require(low and high and low <= high, "invalid clock range")
        else:
            require(low is high is None, "unexpected clock range")
        require(
            (gap is not None) == (valid >= 2)
            and (gap is None or sampler.positive(gap)),
            "invalid gap",
        )
        if start is None or end is None:
            issues.append("missing_bracket")
        if missing:
            issues.append("missing_mhz")
        if inside < rule["min_inside"]:
            issues.append("too_few_inside")
        if gap is not None and gap > rule["max_gap_ns"]:
            issues.append("long_gap")
        endpoints = [(start, left), (end, right)]
        require(
            all(i is not None or v is None for i, v in endpoints), "missing bracket"
        )
        require(
            sum(i is not None and v is None for i, v in endpoints) <= missing,
            "missing clock",
        )
        require(
            sum(v is not None for _, v in endpoints) + inside <= valid,
            "invalid covered bracket",
        )
    require(
        clock["issues"] == issues and clock["covered"] is (not issues),
        "inconsistent coverage",
    )


def replay(files):
    """Validate all 96 blocks before computing any subset of pairs."""
    (run,) = decode(files["run"])
    mode = run.get("interleaved")
    require(mode in (None, "True"), "invalid interleaving")
    require(
        all(
            re.fullmatch("[0-9a-f]{64}", run[k + "_sha256"])
            for k in ("fits", "summary", "blocks")
        ),
        "invalid digest",
    )
    require(run["blocks_sha256"] == digest(files["blocks"]), "changed block data")
    require(
        run["features"] == FEATURES and run["warmup_source"] in ("row", "protocol"),
        "unexpected fit protocol",
    )
    period, warmup, samples = (
        int(run[k]) for k in ("interval_ns", "warmup_ms", "samples")
    )
    stable = number(run["consistent"])
    require(period > 0 and warmup > 0 and samples >= 0, "invalid sampling metadata")
    require(
        (type(stable) is bool if samples else stable is None),
        "invalid consistency flag",
    )
    rows = []
    blocks = decode(files["blocks"])
    require(len(blocks) == len(CASES) * 24, "incomplete fit matrix")
    for i, block in enumerate(blocks):
        require(block.get("interleaved") == mode, "mixed fit protocols")
        row = {k: number(block[k]) for k in BLOCK if k != "model"}
        if mode:
            row["interleaved"] = True
        row.update(
            operation="fit",
            model=block["model"],
            times_ns=list(map(int, block["times_ns"].split())),
        )
        if run["warmup_source"] == "row":
            row["warmup_ms"] = warmup
        case, position = divmod(i, 24)
        index, order = divmod(position, 2)
        phase, pair = divmod(index, 6)
        require(
            key(row) == (*CASES[case], (3, 12)[phase])
            and row["steps"] == 12
            and row["rate"] == 0.002
            and row["round"] == index
            and row["order"] == order
            and row["recorded"] is ((pair + phase + order) % 2 == 0),
            f"unexpected fit or order in block {i}",
        )
        if mode and order:
            evidence = (*CLOCK, "missing_mhz", "issues")
            require(
                fields(block, evidence) == fields(blocks[i - 1], evidence),
                "inconsistent shared clock evidence",
            )
        elif i:
            gap = row["start_unix_ns"] - rows[-1]["end_unix_ns"]
            require(gap >= warmup * 1_000_000, "short warmup")
        if position:
            last = rows[-1]
            require(
                last["shared_setup_ns"] == row["shared_setup_ns"],
                "changed resident setup",
            )
            if not row["recorded"] and position > 1:
                require(
                    row["first_fit_ns"] == rows[case * 24 + 1]["first_fit_ns"],
                    "changed first eager fit",
                )
        rows.append(row)
    report = sampler.analyze(rows, [], period)
    require(not report["timing_issues"], str(report["timing_issues"][:1]))
    for block, row in zip(blocks, rows, strict=True):
        c = {k: number(block[k]) for k in CLOCK}
        c["issues"] = block["issues"].split("|") if block["issues"] else []
        coverage(c, int(block["missing_mhz"]), samples, stable, report["coverage_rule"])
        row["clocks"] = c
    return rows


def spread(clocks):
    if not all(c["covered"] for c in clocks):
        return None
    values = [
        c["sm_mhz_" + k] for c in clocks for k in ("min", "max", "before", "after")
    ]
    return (max(values) - min(values)) / max(values)


def shared_window(a, b):
    """Compare adjacent fits at matching offsets in the two duration vectors."""
    if a["recorded"]:
        a, b = b, a
    eager, recorded = a["times_ns"], b["times_ns"]
    ratios = [r / e for r, e in zip(recorded, eager, strict=True)]
    wall = a["end_unix_ns"] - a["start_unix_ns"]
    return {
        "window_ns": wall,
        "outside_fit_ns": wall - sum(eager) - sum(recorded),
        "adjacent_median_ratio": median(ratios),
        **{
            f"{k}_late_over_early": median(t[32:]) / median(t[:32])
            for k, t in zip((*ARMS, "adjacent"), (eager, recorded, ratios), strict=True)
        },
    }


def statistics(rows, summary_sha256):
    """Use the original fit statistics for every selection, including all pairs."""

    def groups(selection):
        if not selection:
            return {}
        report = {"results": selection, "timing_issues": []}
        return {key(s): s for s in sampler.fit_summary(report)}

    all_groups = groups(rows)
    mode = {"interleaved": True} if rows[0].get("interleaved") else {}
    data = json.dumps(list(all_groups.values()), allow_nan=False) + "\n"
    require(digest(data.encode()) == summary_sha256, "different full fit summary")
    selected = {k: [] for k in SCOPES}
    pairs = []
    blocks = iter(rows)
    for group in all_groups.values():
        for pair in group["pairs"]:
            a, b = next(blocks), next(blocks)
            clocks = {row["recorded"]: row["clocks"] for row in (a, b)}
            combined = spread(list(clocks.values()))
            require(combined == pair.get("clock_spread"), "inconsistent pair clocks")
            matches = combined is not None and combined <= 0.05
            selected["all"].extend((a, b))
            if pair["covered"]:
                selected["covered"].extend((a, b))
            if matches:
                selected["within_5pct"].extend((a, b))
            pairs.append(
                {
                    **mode,
                    **fields(group, ID),
                    **fields(pair, ("round", "recorded_first", "covered")),
                    "within_5pct": matches,
                    "eager_spread": None if mode else spread([clocks[False]]),
                    "recorded_spread": None if mode else spread([clocks[True]]),
                    "pair_spread": combined,
                    **(shared_window(a, b) if mode else {}),
                    **metrics(pair),
                }
            )
    totals = []
    for scope, subset in selected.items():
        summaries = all_groups if scope == "all" else groups(subset)
        for case, group in all_groups.items():
            stats = summaries.get(case, {})
            paired = stats.get("pairs", [])
            clocks = [r["clocks"] for r in subset if key(r) == case]
            by_order = {}
            if mode:
                for first, arm in zip((False, True), ARMS, strict=True):
                    ordered = [p for p in paired if p["recorded_first"] is first]
                    for k in ("median_ratio", "p95_ratio"):
                        by_order[f"{arm}_first_{k}"] = (
                            median(p[k] for p in ordered) if ordered else None
                        )
            totals.append(
                {
                    **mode,
                    **fields(group, ID),
                    "scope": scope,
                    "pairs": len(paired),
                    "recorded_first": sum(p["recorded_first"] for p in paired),
                    "covered_pairs": stats.get("covered_pairs", 0),
                    "spread_across_pairs": spread(clocks) if clocks else None,
                    **metrics(stats),
                    **by_order,
                    **{
                        f"{name}_{field}": op((p[field] for p in paired), default=None)
                        for field in ("median_ratio", "p95_ratio")
                        for name, op in (("min", min), ("max", max))
                    },
                    **{field: stats.get(field) for field in sampler.FIT_ERRORS},
                }
            )
    return {"pairs": encode(pairs), "summary": encode(totals)}


def metrics(stats):
    return {
        **{
            f"{arm}_{field}": stats.get(arm, {}).get(field)
            for arm in ARMS
            for field in ("median_ns", "p95_ns", "fits_per_second", "rows_per_second")
        },
        "median_ratio": stats.get("median_ratio"),
        "p95_ratio": stats.get("p95_ratio"),
    }


def process(args, trial):
    names = ("run", "blocks", "pairs", "summary")
    paths = {k: args.directory / f"{k}{trial}.csv" for k in names}
    if args.source:
        fits, summary = args.source
        files = archive(fits.read_bytes(), summary.read_bytes(), args.warmup_ms)
    else:
        files = {k: paths[k].read_bytes() for k in ("run", "blocks")}
    (run,) = decode(files["run"])
    files.update(statistics(replay(files), run["summary_sha256"]))
    for k, data in files.items():
        if args.write:
            paths[k].write_bytes(data)
        require(paths[k].read_bytes() == data, f"mismatched {paths[k]}")
    pairs = decode(files["pairs"])
    covered = sum(p["covered"] == "True" for p in pairs)
    matched = sum(p["within_5pct"] == "True" for p in pairs)
    print(
        f"Run {trial} verified {len(pairs)} pairs, {covered} covered, {matched} within 5%"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=int)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--source", nargs=2, type=Path, metavar=("FITS", "SUMMARY"))
    parser.add_argument(
        "--warmup-ms", type=int, help="required for legacy measurements"
    )
    parser.add_argument(
        "--write", action="store_true", help="export verified CSV files"
    )
    args = parser.parse_args()
    if args.source and len(args.runs) != 1:
        parser.error("--source needs exactly one run number")
    if not args.source and (args.write or args.warmup_ms is not None):
        parser.error("--write and --warmup-ms require --source")
    if not args.runs:
        args.runs = sorted(int(p.stem[3:]) for p in args.directory.glob("run*.csv"))
    if not args.runs:
        parser.error("no archived runs")
    try:
        for trial in args.runs:
            process(args, trial)
    except (
        ArithmeticError,
        KeyError,
        IndexError,
        OSError,
        TypeError,
        ValueError,
        csv.Error,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
