# usage: startup.py STUDY_PATH TEMP_TABLES_DIR [--export NEW_EMPTY_PATH]
"""Summarize startup costs and check every table from the original study reader."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

DETAIL = {
    "resident": ("setup.tsv", "warm.tsv"),
    "affinity": ("first.tsv",),
    "tracking": ("startup.tsv",),
    "menus": ("process.tsv",),
    "portable": ("process.tsv",),
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(table):
    with table.open(encoding="ascii", newline="") as src:
        rows = list(csv.DictReader(src, delimiter="\t"))
    require(rows and all(None not in r and all(r.values()) for r in rows), table.name)
    return rows


def table(header, rows):
    lines = [header.replace(" ", "\t")]
    lines.extend("\t".join(map(str, row)) for row in rows)
    return ("\n".join(lines) + "\n").encode("ascii")


def positive(value):
    number = int(value)
    require(number > 0, "invalid duration or size")
    return number


def warmup(processes, requests):
    groups = defaultdict(dict)
    for row in requests:
        name = row["process"]
        if name.isdecimal():
            name = "part" + name
        require(name in processes, "unexpected process")
        mode, n, budget = row["mode"], int(row["n"]), int(row["budget"])
        require(mode in ("host", "queue", "capture", "eager"), "unknown mode")
        require(n in (1, 32) and budget in (32, 128), "unknown warm-up condition")
        group = groups[processes[name], mode, n, budget]
        require(name not in group, "duplicate warm request")
        group[name] = positive(row["ns"])
    rows = []
    for key, group in sorted(groups.items()):
        require(len(group) == 8, "expected eight processes per condition")
        values = group.values()
        rows.append(
            (
                *key,
                len(values),
                min(values),
                f"{median(values):.1f}",
                f"{sum(values) / len(values):.3f}",
                max(values),
            )
        )
    require(len(requests) == 16 * len(processes), "incomplete warm-up")
    return table("cpus mode n budget processes min_ns median_ns mean_ns max_ns", rows)


def plans(processes, details):
    # The audit and the eight timed processes build the same two inference plans.
    groups = defaultdict(dict)
    for row in details:
        group = groups[int(row["n"])]
        name = row["process"]
        require(name not in group, "duplicate plan")
        group[name] = row
    require(set(groups) == {1, 32}, "plan sizes")
    rows = []
    for n, group in sorted(groups.items()):
        require(group.keys() == processes, "incomplete plan coverage")
        sizes = {
            (positive(r["eager_bytes"]), positive(r["inference_bytes"]))
            for r in group.values()
        }
        require(len(sizes) == 1, "inconsistent plan sizes")
        times = []
        for stage in ("capture_ns", "predict_ns", "prepare_ns"):
            values = [positive(r[stage]) for r in group.values()]
            times.extend((median(values), max(values)))
        rows.append((n, len(group), *sizes.pop(), *times))
    return table(
        "n processes eager_bytes inference_bytes capture_median_ns capture_max_ns "
        "predict_median_ns predict_max_ns prepare_median_ns prepare_max_ns",
        rows,
    )


def preparation(tables):
    stages = "pack_a_ns pack_b_ns setup_a_ns setup_b_ns labels_a_ns labels_b_ns"
    groups = defaultdict(dict)
    for row in read(tables / "startup.tsv"):
        panel, *case = row["key"].split("-")
        group = groups[row["arm"], *case]
        require(panel not in group, "duplicate startup panel")
        group[panel] = [positive(row[k]) for k in stages.split()]
    rows = []
    for row in read(tables / "clocks.tsv"):
        key = tuple(row[k] for k in ("arm", "w", "b", "n", "mode"))
        panels = groups.pop(key, {})
        require(panels.keys() == {"a", "b"}, "incomplete startup panels")
        totals = map(sum, zip(*panels.values(), strict=True))
        rows.append((*key, len(panels), *totals))
    require(not groups, "unexpected startup case")
    header = "arm w b n mode panels " + stages.replace("_ns", "_total_ns")
    return table(header, rows)


def timings(tables):
    # The original cases table already reports the median first-call ratios.
    # Keep the warm sums and controls to locate regressions in individual panels.
    columns = "menu budget panel order warm_a_ns warm_b_ns warm_ratio sham_a sham_b"
    expected = {
        (r["menu"], r["budget"], panel, order)
        for r in read(tables / "cases.tsv")
        for panel in "abcdefgh"
        for order in ("ab", "ba")
    }
    rows = []
    for row in read(tables / "process.tsv"):
        values = tuple(row[k] for k in columns.split())
        require(values[:4] in expected, "duplicate or unexpected menu panel")
        expected.remove(values[:4])
        rows.append(values)
    require(not expected, "incomplete menu panels")
    return table(columns, rows)


def summaries(name, tables):
    details = DETAIL[name]
    checksums = []
    for filename in details:
        digest = hashlib.sha256((tables / filename).read_bytes()).hexdigest()
        checksums.append(f"{digest}  {filename}\n")
    result = {"startup.sha256": "".join(checksums).encode("ascii")}
    if name == "tracking":
        result["preparation.tsv"] = preparation(tables)
    elif name in ("menus", "portable"):
        result["timings.tsv"] = timings(tables)
    else:
        runs = read(tables / "runs.tsv")
        counts = {
            row["process"]: len(row.get("cpus", "fixed").split(","))
            for row in runs
            if row["process"] != "audit"
        }
        expected = {1: 8} if name == "resident" else {1: 8, 2: 8}
        require(Counter(counts.values()) == expected, "CPU groups")
        processes = {r["process"] for r in runs}
        require(len(processes) == len(runs) and "audit" in processes, "process set")
        requests = "warm.tsv" if name == "resident" else "first.tsv"
        result["startup.tsv"] = warmup(counts, read(tables / requests))
        if name == "resident":
            result["plans.tsv"] = plans(processes, read(tables / "setup.tsv"))
    return result


def compare(study, tables):
    generated = summaries(study.name, tables)
    for path in tables.glob("*.tsv"):
        if path.name not in DETAIL[study.name]:
            require(path.name not in generated, f"unexpected table {path.name}")
            generated[path.name] = path.read_bytes()
    expected = {"startup.sha256", *(path.name for path in study.glob("*.tsv"))}
    require(set(generated) == expected, "summary table set")
    for name, data in generated.items():
        require((study / name).read_bytes() == data, f"summary differs in {name}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s STUDY_PATH TEMP_TABLES_DIR [--export NEW_EMPTY_PATH]",
    )
    parser.add_argument("study", type=Path, metavar="STUDY_PATH")
    parser.add_argument("tables", type=Path, metavar="TEMP_TABLES_DIR")
    parser.add_argument("--export", type=Path, metavar="NEW_EMPTY_PATH")
    args = parser.parse_args()
    if args.study.name not in DETAIL:
        parser.error("unknown study")
    if args.export:
        result = summaries(args.study.name, args.tables)
        args.export.mkdir(exist_ok=True)
        require(not any(args.export.iterdir()), "export directory must be empty")
        for name, data in result.items():
            with (args.export / name).open("xb") as out:
                out.write(data)
    else:
        compare(args.study, args.tables)


if __name__ == "__main__":
    main()
