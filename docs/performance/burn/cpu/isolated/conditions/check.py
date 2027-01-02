"""Recompute paired ratios from the archived per-block CPU summaries."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

TAGS = ("idle", "other", "sibling")
METRICS = ("median_ns", "p95_ns")


def read(name):
    with Path(__file__).with_name(name).open(newline="") as file:
        return list(csv.DictReader(file))


def paired(rows):
    """Compute medians of within-repetition ratios, keeping all three conditions."""
    groups = defaultdict(dict)
    settings = set()
    for row in rows:
        settings.add(
            tuple(row[k] for k in ("case", "replay", "cpu", "sibling", "other"))
        )
        group = groups[int(row["rep"])]
        tag = row["condition"]
        if tag not in TAGS or tag in group:
            raise ValueError("unknown or repeated condition")
        group[tag] = row
    if len(settings) != 1:
        raise ValueError("missing or mixed workload and placement")
    for group in groups.values():
        if set(group) != set(TAGS):
            raise ValueError("incomplete repetition")
        for key in ("first_ns", "warm_ns"):
            if len({r[key] for r in group.values()}) != 1:
                raise ValueError(f"mismatched {key}")
    for metric in METRICS:
        samples = {
            tag: [int(group[tag][metric]) for group in groups.values()] for tag in TAGS
        }
        for treatment, reference in (
            ("other", "idle"),
            ("sibling", "idle"),
            ("sibling", "other"),
        ):
            ratios = [
                a / b
                for a, b in zip(samples[treatment], samples[reference], strict=True)
            ]
            yield (
                metric,
                treatment,
                reference,
                median(ratios),
                sum(r > 1 for r in ratios),
            )


def verify(cores, evidence):
    """Pair each block with its own peer. Pooled quantiles need the original calls."""

    if not cores or not evidence:
        raise ValueError("empty comparison")

    def key(row):
        return tuple(row[k] for k in ("trial", "task", "method", "op", "replay"))

    samples = defaultdict(dict)
    for row in cores:
        block = samples[key(row)]
        label = int(row["block"]), row["side"]
        if label in block:
            raise ValueError("duplicate block")
        block[label] = row
    pending = {(label, metric) for label in samples for metric in ("median", "p95")}
    for row in evidence:
        label, metric = key(row), row["metric"]
        if (label, metric) not in pending:
            raise ValueError("unmatched or duplicate metric")
        pending.remove((label, metric))
        block = samples[label]
        peer = "reference" if row["status"] == "control" else "jax"
        count = int(row["blocks"])
        if set(block) != {
            (i, side) for i in range(1, count + 1) for side in ("rust", peer)
        }:
            raise ValueError("incomplete process pairs")
        field = metric + "_ns"
        value = median(
            int(block[i, "rust"][field]) / int(block[i, peer][field])
            for i in range(1, count + 1)
        )
        if not math.isclose(value, float(row["paired_ratio"]), rel_tol=1e-12):
            raise ValueError(f"{label} {metric} ratio mismatch")
    if pending:
        raise ValueError("missing metrics")


def main():
    cores, evidence, probe = map(read, ("cores.csv", "evidence.csv", "probe.csv"))
    if (len(cores), len(evidence), len(probe)) != (432, 28, 108):
        raise ValueError("unexpected archive size")
    verify(cores, evidence)
    print(len(cores), "process blocks", dict(Counter(r["status"] for r in evidence)))
    workloads = {
        (f"{r['task']}-{r['method']}-{r['seed']}", r["replay"]) for r in evidence
    }
    by_case = defaultdict(list)
    for row in probe:
        if (row["case"], row["replay"][:12]) not in workloads:
            raise ValueError("unknown replay")
        if len({row[k] for k in ("cpu", "sibling", "other")}) != 3:
            raise ValueError("overlapping CPU assignments")
        if (
            not 0
            < int(row["median_ns"])
            <= int(row["p95_ns"])
            <= int(row["train_ns"])
            <= int(row["block_ns"])
        ):
            raise ValueError("invalid timing window")
        by_case[row["case"]].append(row)
    if len(by_case) != 3 or any(len(rows) != 36 for rows in by_case.values()):
        raise ValueError("expected 12 repetitions of each of three workloads")
    for name, rows in by_case.items():
        results = list(paired(rows))
        print(name)
        for tag in TAGS:
            cells = [r for r in rows if r["condition"] == tag]
            times = [median(int(r[k]) for r in cells) / 1e6 for k in METRICS]
            ticks = [(int(r["busy_ticks"]), int(r["total_ticks"])) for r in cells]
            if any(not 0 <= x <= n or not n for x, n in ticks):
                raise ValueError("invalid sibling counters")
            print(f"  {tag} P50 {times[0]:.4f} ms P95 {times[1]:.4f} ms", end=" ")
            print(
                "nonzero busy",
                sum(x > 0 for x, _ in ticks),
                "all ticks busy",
                sum(x == n for x, n in ticks),
            )
        for metric, tag, ref, ratio, slower in results:
            print(
                f"  {metric} {tag}/{ref} {ratio:.4f} slower {slower}/{len(rows) // 3}"
            )


if __name__ == "__main__":
    main()
