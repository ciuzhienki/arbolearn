"""Run at the repository root. No compilation, NumPy, or online access required."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from cpu_restarts import compare

ROOT = Path(__file__).resolve().parent
B = "baseline"
D = "shared-tail"
P = "packing"
OFF = "diagnostic-off"
ON = "diagnostic-on"
FAMILIES = {
    "driver": ("driver", {"driver": (D, B)}),
    "copies": (
        "copies",
        {
            "both": ("driver pair", "control pair"),
            "originals": (D, B),
            "copy-control": ("control-copy", B),
            "copy-driver": ("tail-copy", D),
        },
    ),
    "plan": ("plan", {"plan": (P, B)}),
    "diagnostics": ("plan", {"switch": (ON, OFF), "disabled": (OFF, B)}),
}


def resolve(builds, name):
    if name in builds:
        return builds[name]
    x, y = {"driver pair": (D, "tail-copy"), "control pair": (B, "control-copy")}[name]
    return {
        metric: [(a + b) / 2 for a, b in zip(row, builds[y][metric], strict=True)]
        for metric, row in builds[x].items()
    }


def paired(groups, contrasts):
    return compare(
        [
            {
                (case, label): {"trial": resolve(builds, x), B: resolve(builds, y)}
                for case, builds in group.items()
                for label, (x, y) in contrasts.items()
            }
            for group in groups.values()
        ]
    )


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    if not __debug__:
        raise SystemExit("Leave assertions enabled")
    for name, digest in json.loads((ROOT / "manifest.json").read_text())[
        "archive"
    ].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    resources = defaultdict(list)
    with gzip.open(ROOT / "blocks.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            study, case, lane = (row[k] for k in ("experiment", "case", "lane"))
            builds = groups[study][int(row["group"])][case]
            assert lane not in builds
            builds[lane] = {
                metric: list(map(int, row[key].split()))
                for metric, key in (("median", "p50_ns"), ("p95", "p95_ns"))
            }
            resources[study, case, lane].append(row)
    assert sum(len(v) for v in resources.values()) == 1100
    measurements = []
    for (study, case, lane), lines in resources.items():
        ns = sum(int(r["total_ns"]) for r in lines)
        visits = sum(int(r["visits"]) for r in lines)
        measurements.append(
            {
                "experiment": study,
                "case": case,
                "lane": lane,
                "total_ns": ns,
                "visits": visits,
                "visits_s": visits * 1e9 / ns,
                "peak_mib": median(float(r["peak_mib"]) for r in lines),
            }
        )
    write("resources.csv", measurements)
    together = paired(groups["plan"], FAMILIES["plan"][1] | FAMILIES["diagnostics"][1])
    rows = []
    for family, (study, contrasts) in FAMILIES.items():
        for key, tests in paired(groups[study], contrasts).items():
            (case, label), _ = key
            for metric, t in tests.items():
                values = t["ratios"]
                lo, hi = t["family_interval"]
                rows.append(
                    {
                        "family": family,
                        "contrast": label,
                        "case": case,
                        "metric": metric,
                        "ratio": t["median_ratio"],
                        "low": lo,
                        "high": hi,
                        "groups": len(values),
                        "faster": t["faster"],
                        "slower": sum(v > 1 for v in values),
                        "holm": t["holm_p"],
                        "holm54": together[key][metric]["holm_p"]
                        if study == "plan"
                        else "",
                    }
                )
    assert len(rows) == 88
    write("results.csv", rows)
    for r in rows:
        if r["family"] in ("driver", "plan") and r["holm"] <= 0.05 and r["ratio"] > 1:
            print("{family} {case} {metric} {ratio:.4f} Holm {holm:.5g}".format(**r))


if __name__ == "__main__":
    main()
