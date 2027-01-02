"""Recompute paired summaries whose original per-fit logs were not retained."""
# usage: python3 -BS burn_tables.py BURN_REPORTS

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median


def expect(ok, reason):
    if not ok:
        raise ValueError(reason)


def positive(value):
    x = float(value)
    expect(math.isfinite(x) and x > 0, "nonpositive or nonfinite measurement")
    return x


def same_ratio(raw, expected, tolerance):
    expect(
        math.isclose(positive(raw), expected, rel_tol=tolerance),
        f"ratio {raw} vs {expected}",
    )


def table(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        keys = reader.fieldnames
        expect(keys and len(keys) == len(set(keys)) and all(keys), "CSV header")
        rows = list(reader)
    expect(
        rows and all(None not in r and None not in r.values() for r in rows),
        "incomplete CSV",
    )
    return rows


def check_blocks(blocks, order, result, by_first=None, *, tolerance=5.1e-10):
    pairs = []
    for pair in blocks.split():
        a, b = pair.split("/")
        pairs.append((positive(a), positive(b)))
    expect(len(pairs) >= 2, "missing blocks")
    ratios = [x / y for x, y in pairs]
    same_ratio(result, median(ratios), tolerance)
    if order:
        counts = Counter(order)
        expect(
            len(order) == len(pairs)
            and len(counts) == 2
            and len(set(counts.values())) == 1,
            "unbalanced order",
        )
    if by_first:
        expect(set(order) == by_first.keys(), "unknown worker")
        for name, part in by_first.items():
            values = [
                v for label, v in zip(order, ratios, strict=True) if label == name
            ]
            same_ratio(part, median(values), tolerance)
    return pairs


def paired(row):
    """CPU tables keep paired block summaries at two print precisions."""
    count = 0

    def verify(key, ratio, split=None):
        nonlocal count
        count += 1
        return check_blocks(row[key], row["first"], row[ratio], split)

    if "median_pairs_ns" in row or "median_holm" in row:
        series = []
        for stat in ("median", "p95"):
            fields = None
            if stat + "_first_R" in row:
                fields = {k: row[stat + "_first_" + k] for k in "RJ"}
            if "median_pairs_ns" in row:
                values = verify(stat + "_pairs_ns", stat + "_ratio", fields)
            else:
                values = verify(stat + "_ns", stat)
            series.append(values)
        for center, tail in zip(*series, strict=True):
            expect(
                all(x <= y for x, y in zip(center, tail, strict=True)),
                "p95 below median",
            )
    if "pairs_ns" in row:
        verify("pairs_ns", "ratio", {"A": row["a_first"], "B": row["b_first"]})
    for metric, key in [
        ("peak", "peak_mib_pairs"),
        ("resident_mib", "resident_mib_pairs"),
        ("anonymous_mib", "anonymous_mib_pairs"),
    ]:
        if key in row and (row[key] or row[metric + "_ratio"]):
            verify(key, metric + "_ratio")
    for key in row:
        if key.endswith("late_early_ns"):
            prefix = key.removesuffix("late_early_ns")
            ratio = row[prefix + "ratio"] if prefix else row["drift_ratio"]
            expect(bool(row[key]) == bool(ratio), "partial drift")
            if row[key]:
                tol = 5.1e-7 if prefix in ("a_", "b_") else 5.1e-10
                check_blocks(row[key], "", ratio, tolerance=tol)
                count += 1
    return count


def startup(row):
    def ready(arm):
        setup, first = int(row[arm + "_setup_ns"]), int(row[arm + "_first_ns"])
        expect(setup >= 0 and first > 0, "invalid startup times")
        total = setup + first
        expect(total == int(row[arm + "_ready_ns"]), "startup time")
        return total

    def warm(arm):
        # Some medians use scientific notation. Preserve the exact boundary between two fits even when a large time rounds to its neighbour.
        raw = row[arm + "_warm_median_ns"]
        positive(raw)
        return Fraction(raw)

    initial = ready("peer") - ready("rust")
    delta = warm("rust") - warm("peer")
    expect(initial > 0, "different startup regime")
    n = str(1 + math.ceil(initial / delta)) if delta > 0 else ""
    expect(row["break_even_fit"] == n, "time to recover startup")
    return bool(n)


def precision(quality, actions):
    def key(row):
        return tuple(row[k] for k in ("trial", "task", "method", "seed"))

    expected = Counter()
    for row in quality:
        count = int(row["changed_states"])
        expect(count >= 0, "negative changes")
        expect(key(row) not in expected, "duplicate quality row")
        expected[key(row)] = count
    found = Counter()
    changed = set()
    for row in actions:
        expect(row["new"] != row["old"], "unchanged action")
        item = key(row), row["state"]
        expect(item not in changed, "duplicate state")
        changed.add(item)
        found[key(row)] += 1
    expect(expected == found, "action detail mismatch")
    return sum(found.values())


def bins(row):
    changes = 0
    for prefix, size in [("training_", "train_rows"), ("successor_", "aux_rows")]:
        total = 0
        for bucket in ("tied", "within_4_ulp", "near", "separated"):
            key = prefix + bucket
            count = int(row[key + "_rows"])
            flips = int(row[key + "_flips"])
            expect(0 <= flips <= count, "projection changes")
            total += count
            changes += flips
        expect(total == int(row[size]), "projection bin partition")
    return changes


def balanced(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    for label, points in grouped.items():
        n = len(points)
        expect(
            sorted(int(r["pair"]) for r in points) == list(range(1, n + 1)),
            f"pair IDs {label}",
        )
        order = Counter(r["first"] for r in points)
        expect(
            len(order) == 2 and len(set(order.values())) == 1, f"order counts {label}"
        )
        yield label, points


def check_row(row, counts):
    counts["paired medians"] += paired(row)
    if "break_even_fit" in row:
        counts["startup pairs"] += 1
        counts["finite crossover"] += startup(row)
    if "plain_ms" in row:
        same_ratio(
            row["ratio"],
            positive(row["projection_ms"]) / positive(row["plain_ms"]),
            1e-6,
        )
        counts["turn ratios"] += 1
    if "rust_us" in row and "median_ratio" in row:
        same_ratio(
            row["median_ratio"],
            positive(row["rust_us"]) / positive(row["peer_us"]),
            5.1e-8,
        )
        counts["update ratios"] += 1
    if "mean_delta" in row and "start_delta" in row:
        expect(
            float(row["mean_delta"]) == float(row["start_delta"]) == 0,
            "return mismatch",
        )
        counts["return pairs"] += 1
    if "train_disagreements" in row:
        expect(
            int(row["train_disagreements"]) == int(row["infer_disagreements"]) == 0,
            "recorded disagreements",
        )
        counts["matched outputs"] += 1
    if "training_tied_rows" in row:
        counts["projection flips"] += bins(row)
        counts["projections"] += 1
    if "graph_p50_ms" in row:
        expect(
            float(row["max_weight_diff"]) == float(row["max_loss_diff"]) == 0,
            "graph training",
        )
        counts["graph fit pairs"] += 1


def check_table(rows, counts):
    for row in rows:
        check_row(row, counts)
    for key in rows[0]:
        if not key.endswith(("_ns", "_ms", "_us")):
            continue
        tail = key.replace("median", "p95").replace("p50", "p95")
        if tail == key or tail not in rows[0]:
            continue
        for row in rows:
            if key == "median_pairs_ns" or (
                key == "median_ns" and "median_holm" in row
            ):
                # Matched blocks are checked by paired().
                continue
            values = row[key].split()
            upper = row[tail].split()
            if row.get("phase") == "pilot" and key in (
                "write_median_ns",
                "transaction_median_ns",
            ):
                expect(not values and not upper, "unexpected pilot timing")
                continue
            expect(values and len(values) == len(upper), "missing percentile")
            for a, b in zip(values, upper, strict=True):
                expect(positive(a) <= positive(b), "inverted percentiles")
                counts["percentile pairs"] += 1


def recorded_paths(catalog):
    # The same paths also contain test-data fixtures with overlapping column names.
    paths = []
    for group in catalog["groups"]:
        if group["id"].startswith("burn-"):
            for member in group["files"]:
                path = Path(member["path"])
                if path.suffix == ".csv":
                    paths.append(path.relative_to("docs/performance/burn"))
    expect(
        paths
        and len(paths) == len(set(paths))
        and all(".." not in p.parts for p in paths),
        "Burn table list",
    )
    return sorted(paths)


def cross_check(root, counts, folder, summary, files, arms, trial):
    raw = []
    for name in files:
        raw.extend(table(root / folder / (name + ".csv")))
    # Each GPU row contains train and infer times. CPU rows name just one operation.
    keys = [x for x in (trial, "task", "layout", "op") if x in raw[0]]
    groups = dict(balanced(raw, keys))
    counts["balanced pairs"] += len(raw)
    expected = {
        (key, op)
        for key in groups
        for op in ([key[keys.index("op")]] if "op" in keys else ["train", "infer"])
    }
    for row in table(root / folder / (summary + ".csv")):
        key = tuple(row["trial" if k == trial else k] for k in keys)
        expect((key, row["op"]) in expected, "unmatched summary")
        expected.remove((key, row["op"]))
        group = groups[key]
        expect(int(row["blocks"]) == len(group), "wrong number of blocks")
        for stat in ("median", "p95"):
            op = "" if "op" in keys else row["op"] + "_"
            suffix = f"_{op}{stat}_ns"
            left, right = arms
            ratio = median(
                positive(r[left + suffix]) / positive(r[right + suffix]) for r in group
            )
            # The three shorter exports round to seven significant digits.
            tolerance = 5.1e-7 if folder == "cpu" or summary == "summary" else 2e-15
            same_ratio(row[stat + "_ratio"], ratio, tolerance)
            counts["independent ratios"] += 1
            if trial is None and stat == "median" and row["op"] == "train":
                print(
                    folder, row["task"], len(group), "training ratio", round(ratio, 6)
                )
    expect(not expected, "missing summary")


def audit(root):
    counts = Counter()
    catalog = json.loads(Path("data/catalog.json").read_text())
    for member in recorded_paths(catalog):
        try:
            rows = table(root / member)
            counts["tables"] += 1
            counts["records"] += len(rows)
            check_table(rows, counts)
        except (ValueError, KeyError) as issue:
            raise ValueError(f"{member} {issue}") from issue
    counts["action changes"] = precision(
        table(root / "quality.csv"), table(root / "actions.csv")
    )
    for _, points in balanced(table(root / "cpu/tables/followup.csv"), ["host", "op"]):
        counts["balanced pairs"] += len(points)
    for summary, files in [
        ("autodiff", ["autodiff-pairs"]),
        ("autodiff-arm", ["autodiff-arm-f", "autodiff-arm-s"]),
    ]:
        cross_check(root, counts, "cpu", summary, files, ("rust", "reference"), "trial")
    for case, arms, key in [
        ("static", ("rust", "jax"), None),
        ("live-adam", ("live", "base"), None),
        ("gradient-roots", ("on", "off"), "trial"),
        ("gradient-roots/jax", ("rust", "peer"), "report"),
    ]:
        summary = "summary" if case == "static" else "timing"
        cross_check(
            root, counts, "profiling/a16-" + case, summary, ["pairs"], arms, key
        )
    for label, value in counts.items():
        print(label, value)
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path)
    audit(cli.parse_args().reports)
