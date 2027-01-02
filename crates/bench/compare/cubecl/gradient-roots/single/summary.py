"""Recompute paired warm and startup statistics from the archived process rows."""

import csv
import math
import sys
from pathlib import Path
from statistics import median

from review import DOCS, PANELS, PROJECT, SIDES

sys.path.insert(0, str(PROJECT / "crates/device/bench"))
from _regression.paired import apply_holm, sign_probability
from control_config import pair_order

OPS = ("train", "infer")
METRICS = ("median", "p95")


def rows(folder, name):
    with (folder / f"{name}.csv").open(newline="") as f:
        yield from csv.DictReader(f, strict=True)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def verify(series, measured, gate):
    for key, sample in series.items():
        row = measured[key]
        bounds = sample.get("family_interval")
        check = {
            "paired_ratio": median(sample["ratios"]),
            "legacy_holm": sample.get("holm_p"),
            "family_size": sample.get("family_size"),
            "family_low": bounds[0] if bounds else None,
            "family_high": bounds[1] if bounds else None,
        }
        require(
            all(row[k] == ("" if v is None else str(v)) for k, v in check.items()),
            f"changed statistics for {key}",
        )
        require(
            row["gated"] == str(gate)
            and row["legacy_regression"] == str(sample.get("regression", "")),
            f"changed gate for {key}",
        )
        pooled = float(row["pooled_ratio"])
        require(
            math.isclose(float(row["single_us"]) / float(row["peer_us"]), pooled),
            "mismatched pooled ratio",
        )
        # The leave-one-out extrema are retained summaries. Rebuilding them needs raw calls.
        top = float(row["drop_one_high"])
        require(
            0 < float(row["drop_one_low"]) <= top < math.inf
            and float(row["limit"]) == 1.05,
            "bad sensitivity interval",
        )
        status = "unresolved"
        if bounds and bounds[0] > 1.05:
            status = "outside"
        elif bounds and max(bounds[1], pooled, top) <= 1.05:
            status = "within"
        require(row["status"] == status, f"changed 5% screen for {key}")


def summarize(folder):
    pairs = list(rows(folder, "pairs"))
    programs = list(rows(folder, "programs"))
    require(len(programs) == 3, "wrong number of programs")
    programs = {r["arm"]: r["sha256"] for r in programs}
    require(
        set(programs) == {"off", "single", "dual"} and len(set(programs.values())) == 3,
        "unexpected program set",
    )
    evidence = list(rows(folder, "evidence"))
    quality = list(rows(folder, "quality"))
    i = j = k = 0
    print(
        "report task ready_delta_ms reserved_delta_MiB extra_fits train_median train_p95 infer_median infer_p95"
    )
    for report, (arm, _, tasks, n, seed) in PANELS.items():
        series = {}
        measured = {}
        for task in tasks:
            key = report, task
            batch = pairs[i : i + n]
            i += n
            q = quality[j]
            require(
                q["program_sha256"] == programs["single"]
                and q["comparison_sha256"] == programs[arm],
                "wrong arm",
            )
            for side, _ in SIDES:
                for op in OPS:
                    require(
                        all(
                            0
                            < int(r[f"{side}_{op}_median_ns"])
                            <= int(r[f"{side}_{op}_p95_ns"])
                            for r in batch
                        ),
                        "invalid quantiles",
                    )
            j += 1
            require(
                (q["report"], q["task"]) == key and int(q["pairs"]) == n,
                "wrong summary cell",
            )
            for idx, (s, reverse) in enumerate(
                zip(batch, pair_order(n, seed), strict=True), 1
            ):
                require(
                    (s["report"], s["task"]) == key
                    and int(s["pair"]) == idx
                    and s["first"] == SIDES[reverse][0],
                    "wrong worker order",
                )
                for op in OPS:
                    mhz = [
                        int(s[f"{side}_{op}_mhz_{t}"])
                        for side, _ in SIDES
                        for t in ("before", "after")
                    ]
                    require(
                        min(mhz) > 0 and (max(mhz) - min(mhz)) / max(mhz) <= 0.05,
                        "bad clock endpoints",
                    )
                for side, _ in SIDES:
                    ready, setup, first = [
                        int(s[f"{side}_{field}_ns"])
                        for field in ("ready", "setup", "first")
                    ]
                    require(
                        min(setup, first) > 0 and ready == setup + first,
                        "wrong first fit",
                    )
            delta = [int(s["single_ready_ns"]) - int(s["peer_ready_ns"]) for s in batch]
            require(
                float(q["ready_paired_delta_ms"]) == median(delta) / 1e6
                and int(q["ready_slower"]) == sum(d > 0 for d in delta),
                "wrong startup delta",
            )
            for op in OPS:
                require(
                    int(q[f"{op}_disagreement_pairs"])
                    == sum(int(p[f"{op}_disagreements"]) > 0 for p in batch),
                    "inconsistent action comparison",
                )
            for side, _ in SIDES:
                for metric in ("peak_mib", "gpu_resident_mib"):
                    field = f"{side}_{metric}"
                    require(
                        float(q[field]) == max(float(r[field]) for r in batch),
                        f"inconsistent {field}",
                    )
                for metric in ("cpu_ms", "runnable_ms", "slices"):
                    field = f"{side}_train_{metric}"
                    require(
                        all(0 <= float(r[field]) < math.inf for r in batch),
                        f"invalid {field}",
                    )
                for kind, scale in (
                    ("ready", 1e6),
                    ("setup", 1e6),
                    ("first", 1e6),
                    ("reserved_bytes", 1),
                    ("live_bytes", 1),
                ):
                    start = scale != 1
                    out = side + "_" + kind + ("_ms" if start else "")
                    src = side + "_" + kind + ("_ns" if start else "")
                    require(
                        float(q[out]) == median(int(r[src]) for r in batch) / scale,
                        f"inconsistent {out}",
                    )
            for field in ("setup", "first", "train_median"):
                change = (
                    median(
                        int(p[f"single_{field}_ns"]) - int(p[f"peer_{field}_ns"])
                        for p in batch
                    )
                    / 1e6
                )
                require(
                    float(q[f"{field}_paired_delta_ms"]) == change, "wrong paired cost"
                )
            for label, _ in SIDES:
                first = (
                    median(
                        d
                        for d, p in zip(delta, batch, strict=True)
                        if p["first"] == label
                    )
                    / 1e6
                )
                require(
                    float(q[f"ready_if_{label}_first_ms"]) == first,
                    "wrong conditional startup",
                )
            printed = []
            for op in OPS:
                for metric in METRICS:
                    row = evidence[k]
                    k += 1
                    cell = task, op, metric
                    require(
                        (row["report"], row["task"], row["op"], row["metric"])
                        == (report, *cell),
                        "wrong timing cell",
                    )
                    field = f"_{op}_{metric}_ns"
                    ratios = [
                        int(r["single" + field]) / int(r["peer" + field]) for r in batch
                    ]
                    require(min(ratios) > 0, "invalid quantile")
                    series[cell] = {
                        "ratios": ratios,
                        "p": sign_probability(sum(x > 1 for x in ratios), n),
                    }
                    measured[cell] = row
                    printed.append(f"{median(ratios):.4f}/{row['status']}")
            mib = (
                float(q["single_reserved_bytes"]) - float(q["peer_reserved_bytes"])
            ) / 2**20
            saved = -float(q["train_median_paired_delta_ms"])
            fits = (
                math.ceil(max(0, median(delta) / 1e6) / saved)
                if arm == "off" and saved > 0
                else "-"
            )
            print(*key, f"{median(delta) / 1e6:+.2f}", f"{mib:+.0f}", fits, *printed)
        gated = report != "pilot"
        if gated:
            apply_holm({a: {"paired": {a[-1]: v}} for a, v in series.items()})
        verify(series, measured, gated)
    require((i, j, k) == (len(pairs), len(quality), len(evidence)), "trailing data")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS / "single")
