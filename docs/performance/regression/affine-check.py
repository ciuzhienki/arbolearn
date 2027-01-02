"""Audit affine search timings or rerun the crossed budgets from the repository root."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path("crates/device/bench").resolve()))
from _regression.identity import check_workloads
from _regression.paired import (
    apply_holm,
    compare_blocks,
    sign_probability,
    summarize,
    valid_block,
)
from _regression.workloads import ALL_CASES, ALTERNATIVE_CASES, ROOT_CASES, TREE_CASES
from _timing import p95

# Preserve the order of all three invocations. No additions to the default gate.
CROSS = {
    f"shuffled-{n}x{budget}": ALL_CASES[f"shuffled-{n}"]._replace(width=budget)
    for n, budget in ((65, 17), (1023, 45), (1023, 17), (65, 45), (257, 17), (257, 45))
}
CASES = ALL_CASES | CROSS
FAMILIES = (
    ("single-tree", "forest", "parallel"),
    tuple(f"{order}-{n}" for n in (65, 257, 1023) for order in ("ordered", "shuffled")),
    tuple(CROSS),
)
ALLOCATION = (tuple(TREE_CASES | ROOT_CASES), tuple(ALTERNATIVE_CASES))
ENGINES = ("rust", "jax")
METRICS = {"median": median, "p95": p95}


def check(ok, label):
    if not ok:
        raise ValueError(f"inconsistent {label}")


def export(report, names):
    options = report["options"]
    allocation = names in ALLOCATION
    expected = {
        "blocks": 16,
        "repeat": 57,
        "warmup": 5,
        "seed": 20261225,
        "workers": 1,
        "cuda": None,
        "native_only": False,
    }
    if allocation:
        expected.update(repeat=41, seed=20261227, gate=True)
    check(
        all(
            type(options[k]) is type(v) and options[k] == v for k, v in expected.items()
        ),
        "run options",
    )
    check(
        len(report["cpu_affinity"]) == 1 and set(report["threads"].values()) == {"1"},
        "CPU contract",
    )
    (host,) = (arch for arch in ("x86_64", "aarch64") if arch in report["platform"])
    data = report["results"]
    orders = (names, names[::-1]) if names == tuple(CROSS) else (names,)
    check(tuple(data) == tuple(options["case"]) and tuple(data) in orders, "case order")
    rebuilt = {}
    rows = []
    for name, old in data.items():
        case = CASES[name]
        check(
            case.metadata() == old["case"]
            and case.units == (old["unit"], old["count"]),
            name,
        )
        errors = old["max_abs_error"]
        check(
            set(errors)
            == {"action", "visits", "value", "improved", "qvalues", "policy_value"},
            name,
        )
        check(
            errors["action"] == errors["visits"] == 0
            and all(
                type(e) in (int, float) and 0 <= e <= 2e-12 for e in errors.values()
            ),
            name,
        )
        check(
            old["jax"]["device"] == "cpu"
            and old["rust"]["numpy"] == old["jax"]["numpy"],
            name,
        )
        row = {
            "cpu": host,
            "case": name,
            "roots": case.rows,
            "visits": case.width,
            "max_error": max(errors.values()),
        }
        if allocation:
            check(old["jax"]["jit_enabled"] is True, "disabled JIT")
            check_workloads(name, old["jax"], old["rust"])
            row["workload_sha256"] = old["rust"]["workload_sha256"]
        for engine in ENGINES:
            worker = old[engine]
            check(
                0 < worker["peak_mib"] < math.inf and 0 < worker["first_ns"] < math.inf,
                name,
            )
            blocks = worker["blocks_ns"]
            check(
                len(blocks) == 16
                and all(valid_block(b, expected["repeat"]) for b in blocks),
                name,
            )
            summary = summarize(blocks, case.units[1])
            check(all(worker[k] == v for k, v in summary.items()), name)
            row[f"{engine}_first_ms"] = f"{worker['first_ns'] / 1e6:.6f}"
            for metric in METRICS:
                row[f"{engine}_{metric}_us"] = summary[f"{metric}_us"]
            row[f"{engine}_visits_s"] = round(summary["per_second"])
            row[f"{engine}_peak_mib"] = worker["peak_mib"]
        for metric, quantile in METRICS.items():
            for engine in ENGINES:
                row[f"{engine}_{metric}_blocks_ns"] = " ".join(
                    str(quantile(b)) for b in old[engine]["blocks_ns"]
                )
        rebuilt[name] = {
            "paired": compare_blocks(*(old[e]["blocks_ns"] for e in ENGINES))
        }
        rows.append(row)
    apply_holm(rebuilt)
    for row in rows:
        name = row["case"]
        paired = rebuilt[name]["paired"]
        check(json.loads(json.dumps(paired)) == data[name]["paired"], name)
        for metric, stats in paired.items():
            row[f"{metric}_ratio"] = f"{stats['median_ratio']:.6f}"
            row[f"{metric}_holm_p"] = stats["holm_p"]
            if allocation:
                row[f"{metric}_upper"] = stats["family_interval"][1]
    return rows


def replay(rows, names):
    tests = {}
    for name in names:
        row = rows[name]
        case = CASES[name]
        check((int(row["roots"]), int(row["visits"])) == (case.rows, case.width), name)
        check(0 <= float(row["max_error"]) <= 2e-12, name)
        vectors = {}
        for engine in ENGINES:
            check(
                all(
                    0 < float(row[f"{engine}_{key}"]) < math.inf
                    for key in ("first_ms", "peak_mib")
                ),
                name,
            )
            for metric in METRICS:
                vector = list(map(int, row[f"{engine}_{metric}_blocks_ns"].split()))
                check(valid_block(vector, 16), name)
                vectors[engine, metric] = vector
            check(
                all(
                    m <= t
                    for m, t in zip(
                        vectors[engine, "median"], vectors[engine, "p95"], strict=True
                    )
                ),
                name,
            )
            elapsed = float(row[f"{engine}_median_us"])
            check(0 < elapsed <= float(row[f"{engine}_p95_us"]) < math.inf, name)
            check(
                round(case.units[1] * 1e6 / elapsed) == int(row[f"{engine}_visits_s"]),
                name,
            )
        paired = {}
        for metric in METRICS:
            ratios = [
                r / j
                for r, j in zip(
                    vectors["rust", metric], vectors["jax", metric], strict=True
                )
            ]
            check(f"{median(ratios):.6f}" == row[f"{metric}_ratio"], name)
            paired[metric] = {
                "ratios": ratios,
                "p": sign_probability(sum(r > 1 for r in ratios), 16),
            }
        tests[name] = {"paired": paired}
    apply_holm(tests)
    for name, entry in tests.items():
        values = []
        for metric, stats in entry["paired"].items():
            check(stats["holm_p"] == float(rows[name][f"{metric}_holm_p"]), name)
            if names in ALLOCATION:
                high = stats["family_interval"][1]
                check(high == float(rows[name][f"{metric}_upper"]), name)
            values.append(
                f"{median(stats['ratios']):.3f}" + ("*" if stats["regression"] else "")
            )
        print(rows[name]["cpu"], name, *values)


def check_allocation(records):
    rows = {row["case"]: row for row in records}
    for indexed, other in zip(*ALLOCATION, strict=True):
        check(other.startswith(indexed + "-"), "allocation order")
        check_workloads(indexed, rows[indexed], rows[other])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--reports", nargs=3, type=Path, metavar=("ORIGINAL", "PANEL", "CROSS")
    )
    source.add_argument(
        "--csv", type=Path, default=Path(__file__).with_name("affine.csv")
    )
    source.add_argument(
        "--allocation", nargs=2, type=Path, metavar=("INDEXED", "ALTERNATIVE")
    )
    source.add_argument("--measure-cross", type=Path, metavar="JSON")
    cli.add_argument(
        "--reverse", action="store_true", help="time crossed cases in reverse order"
    )
    args = cli.parse_args()
    if args.reverse and not args.measure_cross:
        cli.error("--reverse requires --measure-cross")
    if args.measure_cross:
        from regression import main as measure

        ALL_CASES.update(CROSS)
        names = reversed(CROSS) if args.reverse else CROSS
        options = ["--seed", "20261225", "--blocks", "16", "--repeat", "57", "--gate"]
        sys.exit(
            measure([*options, "--json", str(args.measure_cross), "--case", *names])
        )
    if args.reports or args.allocation:
        paths = args.reports or args.allocation
        families = ALLOCATION if args.allocation else FAMILIES
        reports = [json.loads(path.read_text()) for path in paths]
        for key in ("platform", "python", "cpu_affinity", "threads", "version"):
            check(all(r[key] == reports[0][key] for r in reports[1:]), key)
        versions = {
            (case["rust"]["extension_sha256"], case["jax"]["jax"], case["jax"]["numpy"])
            for report in reports
            for case in report["results"].values()
        }
        check(len(versions) == 1, "builds")
        rows = [
            row
            for report, names in zip(reports, families, strict=True)
            for row in export(report, names)
        ]
        if args.allocation:
            check_allocation(rows)
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    with args.csv.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    groups = {}
    for row in records:
        entries = groups.setdefault(row["cpu"], {})
        check(row["case"] not in entries, "duplicate case")
        entries[row["case"]] = row
    check(bool(groups), "empty table")
    for rows in groups.values():
        families = ALLOCATION if "tracking-binary" in rows else FAMILIES
        check(set(rows) == set().union(*families), "cases")
        if families == ALLOCATION:
            check_allocation(rows.values())
        for family in families:
            replay(rows, family)


if __name__ == "__main__":
    main()
