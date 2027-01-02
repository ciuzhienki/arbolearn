"""Check matched rollouts, independent pilot totals, and the boundary failure."""

import csv
import math
import sys
from itertools import product
from pathlib import Path
from statistics import fmean

ARCHIVE = Path(__file__).with_name("blocks.csv")
METHODS = [
    "mean",
    "action_mean",
    "persist",
    "lag",
    "lag_impulse",
    "single",
    "no_action",
    "full",
]
COUNTS = [
    "train",
    "test",
    "outside",
    "starts",
    "exits",
    "all_starts",
    "early_branches",
    "diagnostic_steps",
    "wall",
]
SCORES = ["mse", "endpoint_mse", "oracle", "regret", "all_regret", "wall_sse"]
# Totals and selected means from the independent Python pilot, in COUNTS order.
TOTAL = {
    1: (25600, 25600, 146, 3200, 0, 3200, 0, 76800, 0),
    8: (25600, 25573, 4588, 3196, 2, 3197, 4, 76716, 9),
}
PILOT = {
    1: (4.31155492e-5, 3.10219044e-7, 5.23118865e-14, 5.75077539e-11, 0.0),
    8: (2.34503664e-4, 1.53118699e-6, 8.22432599e-8, 3.93181275e-5, 2.18145440e-5),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    rows = {}
    with path.open(newline="") as src:
        for r in csv.DictReader(src):
            key = int(r["hold"]), int(r["block"]), r["method"]
            require(key not in rows and None not in r, f"invalid row {key}")
            row = {k: int(r[k]) for k in COUNTS}
            row.update((k, float(r[k])) for k in SCORES)
            require(all(math.isfinite(x) and x >= 0 for x in row.values()), key)
            rows[key] = row
    require(rows.keys() == set(product(TOTAL, range(8), METHODS)), "incomplete panel")
    return rows


def check(rows):
    for hold, expected in TOTAL.items():
        full = [rows[hold, b, "full"] for b in range(8)]
        require(
            tuple(sum(r[k] for r in full) for k in COUNTS) == expected, "work totals"
        )
        for b, ref in enumerate(full):
            unfinished = ref["all_starts"] - ref["starts"]
            require(0 <= unfinished <= ref["exits"], "partial windows")
            require(
                0 <= ref["test"] - 8 * ref["starts"] <= 7 * unfinished, "window length"
            )
            saved = 24 * ref["all_starts"] - ref["diagnostic_steps"]
            require(
                ref["early_branches"] <= saved <= 7 * ref["early_branches"],
                "branch cost",
            )
            for method in METHODS:
                row = rows[hold, b, method]
                require(
                    all(ref[k] == row[k] for k in [*COUNTS, "oracle"]),
                    "mismatched paths",
                )
                require(row["wall_sse"] <= row["mse"] * row["test"], "wall error")
                if not unfinished:
                    require(row["regret"] == row["all_regret"], "window subset")
                if method in {"lag", "persist", "no_action"}:
                    require(
                        row["regret"] == rows[hold, b, "mean"]["regret"], "coast tie"
                    )
                if method != "full":
                    for k in ("mse", "endpoint_mse", "regret", "all_regret"):
                        require(ref[k] < row[k], (hold, b, method, k))
        values = [
            fmean(rows[hold, b, m]["mse"] for b in range(8))
            for m in ("mean", "lag_impulse", "full")
        ]
        values.extend(fmean(r[k] for r in full) for k in ("endpoint_mse", "regret"))
        for a, b in zip(values, PILOT[hold], strict=True):
            require(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-18), (a, b))
        fraction = sum(r["wall_sse"] for r in full) / sum(
            r["mse"] * r["test"] for r in full
        )
        require(round(fraction, 4) == (0.8315 if hold == 8 else 0), "wall share")
        print(
            f"hold={hold}  mse={values[2]:.6g}  regret={values[-1]:.6g}  wall={fraction:.2%}"
        )
    require(rows[8, 3, "single"]["endpoint_mse"] > 1e9, "missing extrapolation failure")


if __name__ == "__main__":
    reference = read(ARCHIVE)
    check(reference)
    if len(sys.argv) == 2:
        replay = read(Path(sys.argv[1]))
        for key, expected in reference.items():
            for k, v in expected.items():
                require(
                    math.isclose(replay[key][k], v, rel_tol=1e-7, abs_tol=1e-18),
                    (key, k),
                )
