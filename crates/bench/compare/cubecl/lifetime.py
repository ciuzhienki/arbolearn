"""Convert gradient_lifetime logs or {"samples": [...]} reports to CSV.

For each model and mode compare the RSS slopes over 1,024–4,096 and
4,096–16,384 updates. Express the smaller positive growth in KiB per
12,288 updates, or zero if either interval is flat or falling. This keeps
one isolated peak or the first eager backward from failing the gate.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

SCHEDULE = (
    ("baseline", 0),
    ("train", 1024),
    ("train", 3072),
    ("train", 12288),
    ("first_eager", 1),
    ("next_eager", 16),
)
COUNTERS = (
    "rows",
    "updates",
    "measured_updates",
    "calls",
    "elapsed_ns",
    "rss_kib",
    "hwm_kib",
)
POOL = ("allocations", "live_bytes", "padding_bytes", "reserved_bytes")


def samples(text):
    if "test result: FAILED" in text:
        raise ValueError("Rust test failed")
    marker = "gradient_lifetime "
    if marker in text:
        return [
            json.loads(line.split(marker, 1)[1])
            for line in text.splitlines()
            if marker in line
        ]
    try:
        report = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(report, dict) and isinstance(report.get("samples"), list):
        return report["samples"]
    raise ValueError("expected a samples array or gradient_lifetime log")


def counters(data, fields):
    for key in fields:
        if type(data.get(key)) is not int or data[key] < 0:
            raise ValueError(f"invalid {key}")


def validate(row):
    if not isinstance(row, dict) or row.get("model") not in ("mlp", "residual"):
        raise ValueError("invalid model")
    if type(row.get("recorded")) is not bool:
        raise ValueError("invalid recorded flag")
    for key in ("rate", "loss"):
        if type(row.get(key)) not in (float, int) or not math.isfinite(row[key]):
            raise ValueError(f"invalid {key}")
    counters(row, COUNTERS)
    if (
        not row["rows"]
        or row["rate"] <= 0
        or not row["rss_kib"]
        or row["hwm_kib"] < row["rss_kib"]
    ):
        raise ValueError("invalid batch size, learning rate or memory reading")
    pool = row.get("allocator")
    if "allocator" not in row or (pool is not None and not isinstance(pool, dict)):
        raise ValueError("invalid allocator")
    if pool is not None:
        counters(pool, POOL)


def trajectory(trial, rows):
    if len(rows) != len(SCHEDULE):
        raise ValueError("incomplete or duplicate trajectory")
    start, early, middle, end, _, _ = rows
    measured = high = 0
    for row, (phase, calls) in zip(rows, SCHEDULE, strict=True):
        measured += calls
        if (
            row.get("phase") != phase
            or row["calls"] != calls
            or row["measured_updates"] != measured
            or row["updates"] != start["updates"] + measured
            or bool(row["elapsed_ns"]) != bool(calls)
            or row["hwm_kib"] < high
            or row["rows"] != start["rows"]
            or row["rate"] != start["rate"]
            or bool(row["allocator"]) != bool(start["allocator"])
        ):
            raise ValueError(f"inconsistent {phase} sample at update {measured}")
        high = row["hwm_kib"]
        result = {
            "schema_version": 1,
            "trial": trial,
            "model": row["model"],
            "recorded": row["recorded"],
            "phase": phase,
            "rate": row["rate"],
            "loss": row["loss"],
            **{k: row[k] for k in COUNTERS},
            **{k: (row["allocator"] or {}).get(k) for k in POOL},
            "rss_delta_kib": row["rss_kib"] - start["rss_kib"],
            "late_rss_kib": None,
            "sustained_rss_kib": None,
        }
        if row is end:
            prior = middle["rss_kib"] - early["rss_kib"]
            late = end["rss_kib"] - middle["rss_kib"]
            result["late_rss_kib"] = late
            result["sustained_rss_kib"] = max(
                0, min(late, prior * end["calls"] // middle["calls"])
            )
        yield result


def read(inputs):
    seen = set()
    for spec in inputs:
        trial, separator, name = spec.partition("=")
        if not separator:
            trial, name = Path(spec).stem.removeprefix("lifetime-"), spec
        path = Path(name)
        groups = {}
        try:
            records = samples(path.read_text(encoding="utf-8"))
            if not trial or not records:
                raise ValueError("missing trial name or samples")
            for row in records:
                validate(row)
                groups.setdefault((row["model"], row["recorded"]), []).append(row)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        for (model, recorded), rows in groups.items():
            key = trial, model, recorded
            try:
                if key in seen:
                    raise ValueError("duplicate trajectory")
                seen.add(key)
                yield from trajectory(trial, rows)
            except ValueError as exc:
                raise ValueError(f"{trial} {model} recorded={recorded}: {exc}") from exc


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", nargs="+", metavar="[TRIAL=]FILE")
    cli.add_argument(
        "--max-sustained-rss-kib", type=int, help="fail above this increment in KiB"
    )
    args = cli.parse_args(argv)
    limit = args.max_sustained_rss_kib
    if limit is not None and limit < 0:
        cli.error("RSS budget must be nonnegative")
    try:
        rows = list(read(args.inputs))
    except (OSError, ValueError, OverflowError) as exc:
        cli.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    failed = False
    for row in rows:
        growth = row["sustained_rss_kib"]
        if limit is not None and growth is not None and growth > limit:
            print(
                f"{row['trial']} {row['model']} recorded={row['recorded']}: "
                f"sustained RSS growth {growth} KiB exceeds {limit} KiB",
                file=sys.stderr,
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
