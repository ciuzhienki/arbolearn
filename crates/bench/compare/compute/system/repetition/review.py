# usage: python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]
"""Validate every registered attempt and recompute paired timing bounds."""

import argparse
import hashlib
import json
import lzma
import math
from fractions import Fraction
from pathlib import Path
from statistics import median

import build
from collect import PANELS, digest
from panel import (
    ARMS,
    BATCHES,
    STEPS,
    check_digest,
    check_panel,
    check_seeds,
    positive,
    require,
)

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]"
FAMILY = 14
MARGIN = Fraction(21, 20)
FLAGS = [
    "--release",
    "--offline",
    "--locked",
    "--features",
    "cpu-fast,mlp-plan",
    "--lib",
    "--no-run",
    "--message-format=json",
    "--target",
    "aarch64-unknown-linux-gnu",
]


def metadata(header, study):
    cfg, host = header["build"], header["host"]
    require(
        header["version"] == 2
        and positive(header["elapsed_ns"])
        and host["arch"] == cfg["arch"] == "aarch64"
        and host["cpu"]
        and host["threads"] == 1
        and host["bits"] == 64
        and positive(host["clock_ns"])
        and len(host["affinity"]) == 1
        and host["affinity"][0] >= 0
        and host["governor"],
        "wrong timing host or clock",
    )
    check_digest(cfg["binary"])
    check_digest(cfg["compiler_trace"])
    require(
        cfg["profile"] == "release"
        and cfg["opt_level"] == 3
        and cfg["home_paths_removed"] is True
        and cfg["cargo_config"] == "empty"
        and cfg["flags"] == FLAGS
        and cfg["compiler_overrides"] is False
        and cfg["incremental"] is False
        and all(cfg[k] for k in ("cross", "zig", "cargo", "rustc"))
        and cfg["study"] == study
        and cfg["source"] == (HERE.parent / "build.sha256").read_text().split()[0]
        and cfg["seeds"] == (HERE / "seeds.sha256").read_text().split()[0]
        and cfg["collector"] == digest(HERE.parent / "collect.py")
        and cfg["sampler"] == digest(HERE.parent / "replay.py")
        and cfg["validator"] == digest(HERE / "panel.py")
        and cfg["runner"] == digest(HERE / "runner.py"),
        "build or study identity",
    )


def files(folder, extension):
    expected = [folder / f"aarch64-{panel}.{extension}" for panel in PANELS]
    require(
        set(folder.iterdir()) == set(expected), "missing or unexpected attempt or panel"
    )
    require(
        all(f.is_file() and not f.is_symlink() for f in expected), "unexpected file"
    )
    return expected


def read(folder, study):
    archives = files(folder, "jsonl.xz")
    attempts = files(folder.parent / (folder.name + "-attempts"), "json")
    headers, seeds, selected = [], [], {}
    pids = set()
    previous = None
    for key, source, attempt in zip(PANELS, archives, attempts, strict=True):
        with lzma.open(source) as stream:
            header = json.loads(stream.readline())
            rows = [json.loads(line) for line in stream]
        metadata(header, study)
        registration = json.loads(attempt.read_bytes())
        require(
            registration
            == {"panel": key, "host": header["host"], "build": header["build"]}
            and header["panel"] == key
            and header["previous"] == previous,
            "registration mismatch",
        )
        if headers:
            require(
                header["build"] == headers[0]["build"]
                and header["host"] == headers[0]["host"],
                "build or host changed between panels",
            )
        previous = digest(source)
        headers.append(header)
        low, high = PANELS[key]
        require(len(rows) == (high - low) * 4, "panel count")
        panel_seeds = [row["seed"] for row in rows[::4]]
        seeds.extend(panel_seeds)
        ids = check_panel(header, rows, panel_seeds, seeds[0])
        require(ids.isdisjoint(pids), "repeated process")
        pids.update(ids)
        header["min_tick_ns"] = min(row["process"]["tick_ns"] for row in rows)
        header["max_median_tick_ns"] = max(
            row["process"]["median_tick_ns"] for row in rows
        )
        if key in ("a", "b"):
            selected[key] = rows
    check_seeds(seeds, headers[0]["build"]["seeds"])
    return headers, selected, archives, attempts


def bound(k, n=32):
    return Fraction(FAMILY * 2 * sum(math.comb(n, j) for j in range(k)), 2**n)


def ratio(rows, reference, candidate):
    pairs = []
    for row in rows:
        times = {t["arm"]: t["elapsed"] for t in row["timings"]}
        before = list(times).index(reference) < list(times).index(candidate)
        pairs.append((Fraction(times[reference], times[candidate]), before))
    values = [v for v, _ in pairs]
    require(len(values) == 32, "expected 32 independent seeds")
    ordered = sorted(values)
    require(bound(8) <= Fraction(1, 20) < bound(9), "wrong interval ranks")
    return {
        "ratio": median(values),
        "low": ordered[7],
        "high": ordered[24],
        "a": median(values[:16]),
        "b": median(values[16:]),
        "ref_first": median(v for v, first in pairs if first),
        "ref_last": median(v for v, first in pairs if not first),
        "losses": sum(v < 1 for v in values),
        "worst": min(values),
        "median_abs_change": median(abs(v - 1) for v in values),
    }


def result(stats, quiet=True):
    lower = min(stats[k] for k in ("low", "a", "b"))
    upper = max(stats[k] for k in ("high", "a", "b"))
    if not quiet:
        return "noise"
    if lower > MARGIN:
        return "faster"
    if upper < 1 / MARGIN:
        return "slower"
    if lower >= 1 / MARGIN and upper <= MARGIN:
        return "inside"
    return "unresolved"


def projections(batch, live, timing):
    """Hidden rows, scalar Q projections and forward multiply counts."""
    if timing["catalog"]:
        hidden = 11 * (STEPS + timing["refreshes"])
        heads = 4 * hidden
    else:
        hidden = STEPS * batch + 2 * live
        heads = STEPS * batch + 8 * live
    return hidden, heads, 127 * (16 * hidden + heads)


def costs(rows, arm):
    batch = rows[0]["batch"]
    samples = []
    for row in rows:
        t = next(t for t in row["timings"] if t["arm"] == arm)
        hidden, heads, products = projections(batch, row["live"], t)
        samples.append(
            {
                "elapsed_ns": t["elapsed"],
                "built_ns": t["built"],
                "setup_ns": t["prepared"] - t["built"],
                "updates_ns": t["advanced"] - t["prepared"],
                "export_ns": t["exported"] - t["advanced"],
                "drop_ns": t["elapsed"] - t["exported"],
                "generate_ns": row["generation"],
                "subset_weights_ns": row["common"],
                "check_ns": row["check"],
                "live": row["live"],
                "abandon_at": row["abandon_at"] if t["fallback"] else 0,
                "refreshes": t["refreshes"],
                "hidden_rows": hidden,
                "heads": heads,
                "multiplies": products,
                "payload_bytes": t["payload"],
            }
        )
    return {
        "batch": batch,
        "arm": arm,
        **{k: median(r[k] for r in samples) for k in samples[0]},
    }


def tables(selected, resolution):
    summary, costs_table = [], []
    for batch in BATCHES:
        rows = [r for key in ("a", "b") for r in selected[key] if r["batch"] == batch]
        control = ratio(rows, "cursor", "repeat")
        minimum = min(t["elapsed"] for row in rows for t in row["timings"])
        resolution_ns = max(
            resolution, max(row["process"]["median_tick_ns"] for row in rows)
        )
        drift = control["ref_first"] / control["ref_last"]
        quiet = (
            minimum >= max(1_000_000, 10_000 * resolution_ns)
            and result(control) == "inside"
            and 1 / MARGIN <= drift <= MARGIN
        )
        contrasts = [("cursor", "cache")]
        if batch != 10:
            contrasts += [("cursor", "fresh"), ("fresh", "cache")]
        for ref, cand in [*contrasts, ("cursor", "repeat")]:
            stats = ratio(rows, ref, cand)
            decision = result(stats, quiet)
            summary.append(
                {
                    "batch": batch,
                    "reference": ref,
                    "candidate": cand,
                    **stats,
                    "minimum_ns": minimum,
                    "control_order_ratio": drift,
                    "resolution_ns": resolution_ns,
                    "decision": decision,
                }
            )
        costs_table.extend(costs(rows, arm) for arm in ARMS)
    require(len(summary) == FAMILY, "family size")
    return summary, costs_table


def render(rows):
    def cell(x):
        return f"{float(x):.8f}" if isinstance(x, Fraction) else str(x)

    lines = ["\t".join(rows[0])]
    lines += ["\t".join(map(cell, row.values())) for row in rows]
    return "\n".join(lines) + "\n"


def run(records, sources):
    manifest = build.inventory()
    require(
        manifest == (HERE / "sources.sha256").read_bytes(), "registered sources changed"
    )
    if sources:
        checked = hashlib.sha256("".join(build.stage.inputs()).encode()).hexdigest()
        require(
            checked == (HERE.parent / "build.sha256").read_text().split()[0],
            "base sources",
        )
    headers, selected, archives, attempts = read(
        records, hashlib.sha256(manifest).hexdigest()
    )
    summary, cost = tables(selected, headers[0]["host"]["clock_ns"])
    checks = []
    for h in headers:
        boundaries = [
            item[side] for item in [h, *h["launches"]] for side in ("before", "after")
        ]
        checks.append(
            {
                "panel": h["panel"],
                "seeds": PANELS[h["panel"]][1] - PANELS[h["panel"]][0],
                "elapsed_ns": h["elapsed_ns"],
                "clock_ns": h["host"]["clock_ns"],
                "min_tick_ns": h["min_tick_ns"],
                "max_median_tick_ns": h["max_median_tick_ns"],
                "process_ns": sum(t["elapsed_ns"] for t in h["launches"]),
                "max_load": max(t["load"][0] for t in boundaries),
                "max_pressure": max(t["pressure_10s"] for t in boundaries),
                "load_before": h["before"]["load"][0],
                "load_after": h["after"]["load"][0],
                "pressure_before": h["before"]["pressure_10s"],
                "pressure_after": h["after"]["pressure_10s"],
            }
        )

    def hashes(paths):
        return "".join(f"{digest(path)}  {path.name}\n" for path in paths)

    return {
        "records.sha256": hashes(archives),
        "attempts.sha256": hashes(attempts),
        "summary.tsv": render(summary),
        "costs.tsv": render(cost),
        "checks.tsv": render(checks),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    outputs = run(args.records, args.sources)
    if args.export:
        args.export.mkdir()
    for name, text in outputs.items():
        dest = (args.export or HERE) / name
        if args.export:
            dest.write_bytes(text.encode())
        require(dest.read_bytes() == text.encode(), f"changed {name}")
    print(outputs["summary.tsv"], end="")
