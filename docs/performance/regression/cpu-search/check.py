"""Replay the x86 round-leader report from per-block quantiles. Standard library."""

import csv
import math
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "bench/compare/cpu/search"), str(ROOT / "crates/device/bench")]
from _regression.paired import apply_holm, sign_probability
from cpu_restarts import compare

MAIN = ["single-tree", "forest", "parallel"]
RULES = ["tracking-multi", "uct-multi", "root-uct-multi", "tracking-wide"]
AMD = ["parallel", "tracking-multi", "root-uct-multi"]
PANEL = [f"{s}-{n}" for n in (65, 257, 1023) for s in ("ordered", "shuffled")]
FAMILIES = {
    "intel-forward": (MAIN, 16, 57),
    "intel-reverse": (MAIN[::-1], 16, 57),
    "intel-panel": (PANEL, 16, 57),
    "intel-rules": (RULES, 16, 41),
    "intel-trial": (["parallel", "forest", *RULES, "shuffled-257"], 16, 41),
    "amd-trial": (AMD, 12, 31),
    "amd-restarts": (AMD, 4, 21),
}
RESTARTS = "amd-restarts"


def check(value, name):
    if not value:
        raise ValueError(f"inconsistent {name}")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts(row, key, n):
    values = list(map(int, row[key].split()))
    check(len(values) == n and min(values) >= 0, key)
    return values


def expected():
    for family, (names, _, _) in FAMILIES.items():
        if family == RESTARTS:
            builds = ["baseline", "leader", "rank-base", "round-cache"]
            groups = 12
        else:
            builds = (
                ["baseline", "leader", "jax"]
                if family.endswith("-trial")
                else ["baseline", "jax"]
            )
            groups = 1
        for i in range(groups):
            for case in names:
                for build in builds:
                    yield family, i + 1, case, build


def timings(path):
    data = {name: [] for name in FAMILIES}
    hashes = {}
    workloads = {}
    items = {}
    for row in rows(path):
        key = (row["family"], int(row["group"]), row["case"], row["build"])
        check(key not in items, "duplicate worker")
        items[key] = row
    check(set(items) == set(expected()), "timing coverage")
    for key in expected():
        family, index, case, build = key
        row = items[key]
        host = family.split("-")[0]
        workload = row["workload"]
        # The Intel trial shuffled new samples with a different seed.
        workload_key = (case, case == "shuffled-257" and family == "intel-trial")
        check(
            re.fullmatch("[0-9a-f]{64}", workload)
            and workloads.setdefault(workload_key, workload) == workload,
            "workload",
        )
        binary = row["extension"]
        if build == "jax":
            check(not binary and not row["max_error"], "JAX reference")
        else:
            check(
                re.fullmatch("[0-9a-f]{64}", binary)
                and hashes.setdefault((host, build), binary) == binary,
                "binary",
            )
            check(0 <= float(row["max_error"]) <= 2e-12, "error")
        _, n, repeat = FAMILIES[family]
        med = counts(row, "block_medians_ns", n)
        tail = counts(row, "block_p95s_ns", n)
        check(all(0 < a <= b for a, b in zip(med, tail, strict=True)), "quantiles")
        hits = counts(row, "tail_counts", n)
        check(max(hits) <= repeat and sum(hits) > n * repeat // 20, "pooled tail")
        check(
            0 < float(row["peak_mib"]) < math.inf and int(row["first_ns"]) > 0,
            "process metadata",
        )
        check(0 < float(row["median_ns"]) <= int(row["p95_ns"]), "pooled quantiles")
        if len(data[family]) < index:
            data[family].append({})
        data[family][index - 1].setdefault(case, {})[build] = {
            "median": med,
            "p95": tail,
        }
    for host in ("amd", "intel"):
        values = [h for (machine, _), h in hashes.items() if machine == host]
        check(len(set(values)) == len(values), "distinct builds")
    return data, hashes, workloads


def direct(records):
    tests = {}
    for case, builds in records.items():
        trial = "leader" if "leader" in builds else "baseline"
        tests[case] = {}
        for target, field in (("jax", "paired"), ("baseline", "previous")):
            if target == trial:
                continue
            tests[case][field] = {}
            for metric, values in builds[trial].items():
                ratios = [
                    x / y for x, y in zip(values, builds[target][metric], strict=True)
                ]
                tests[case][field][metric] = {
                    "ratios": ratios,
                    "median_ratio": median(ratios),
                    "p": sign_probability(sum(x > 1 for x in ratios), len(ratios)),
                }
    apply_holm(tests)
    return tests


def profiles(path, hashes, workloads):
    seen = set()
    for row in rows(path):
        case, build = row["case"], row["build"]
        key = case, build
        check(key not in seen, "duplicate profile")
        seen.add(key)
        check(
            hashes["amd", build] == row["extension"]
            and workloads[case, False] == row["workload"],
            "sample identity",
        )
        check(0 <= float(row["error"]) <= 2e-12, "profile error")
        hits = counts(row, "hits", 3)
        leading = counts(row, "tracking", 3)
        calls = counts(row, "calls", 3)
        cpu = counts(row, "cpu_ns", 3)
        minimum = 4 if case == "parallel" else 2
        check(min(calls) > 0 and min(cpu) >= minimum * 10**9, "sampling windows")
        check(
            all(0 < a <= b for a, b in zip(leading, hits, strict=True)), "tracking hits"
        )
        counts_by_function = [
            sum(leading),
            int(row["backup"]),
            int(row["improve"]),
            int(row["unknown"]),
        ]
        check(
            min(counts_by_function) >= 0 and sum(counts_by_function) <= sum(hits),
            "sample counts",
        )
        print(
            case,
            build,
            "tracking, backup, improve, unknown",
            counts_by_function,
            "of",
            sum(hits),
        )
    check(
        seen
        == {
            (name, b)
            for name in ("parallel", "shuffled-257", "tracking-multi")
            for b in ("baseline", "leader")
        },
        "profile coverage",
    )


def show(label, metrics):
    for name, stats in metrics.items():
        print(
            label,
            name,
            f"{stats['median_ratio']:.4f}",
            "Holm",
            f"{stats['holm_p']:.6g}",
        )


def main():
    data, hashes, workloads = timings(HERE / "timings.csv")
    for family, groups in data.items():
        if family == RESTARTS:
            for (case, build), metrics in compare(groups).items():
                show(f"{case} {build}/baseline", metrics)
        else:
            for case, entry in direct(groups[0]).items():
                for group, metrics in entry.items():
                    show(f"{family} {case} {group}", metrics)
    profiles(HERE / "samples.csv", hashes, workloads)


if __name__ == "__main__":
    main()
