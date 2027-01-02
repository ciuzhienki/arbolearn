"""Verify shared arms and summarize signal effects with the block as the replicate."""

import argparse
import csv
import io
from collections import Counter
from itertools import product
from math import comb, isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev

from panels import ARMS, PANELS, save

LAWS = ("stop", "fail")
GATES = range(2, 9)
PRIMARY = {"review": "rl", "visibility": "pg"}
MARGIN = 0.01
ARMS_SCORED = "upgwlnsr"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(root, study, blocks):
    fits = {(b, law, c): {} for b, law, c in product(blocks, LAWS, GATES)}
    for first in blocks[::4]:
        path = root / study / f"{first}-{first + 3}.csv"
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                require(None not in row and None not in row.values(), f"{path} width")
                law, gate = row["task"].split("-")
                block, arm = int(row["block"]), row["arm"]
                fit = fits[block, law, int(gate)]
                require(first <= block < first + 4 and arm not in fit, f"{path} row")
                fit[arm] = row
    for key, fit in fits.items():
        require(set(fit) == set(ARMS[study]), f"missing arms {key}")
    return fits


def validate(views, review, key):
    block, law, _ = key
    for label in "pl":
        a, b = views[label], review[label]
        skip = {"selected"}
        if label == "p":
            # P is compared with U in the view study and with itself in the review.
            skip.update(
                [
                    "validation_gain",
                    "delta",
                    "se",
                    "wins",
                    "ties",
                    "losses",
                    "worst_seed",
                    "worst_delta",
                ]
            )
        for field in (a.keys() & b.keys()) - skip:
            require(a[field] == b[field], f"{key} {label} replay of {field}")
    for fit in [views, review]:
        for arm, row in fit.items():
            ref = fit[row.get("base", "p")]
            n, valid = int(row["test_n"]), int(row["validation_n"])
            require((n, valid) == (1024, 256), f"{key} sample size")
            require(isfinite(float(row["validation_gain"])), f"{key} gain")
            require(row["train_steps"] == views["p"]["train_steps"], f"{key} log")
            require(
                sum(int(row[k]) for k in ["wins", "ties", "losses"]) == n,
                f"{key} pairs",
            )
            require(0 <= float(row["j"]) <= 1, f"{key} return")
            gain = float(row["j"]) - float(ref["j"])
            require(abs(gain - float(row["delta"])) < 1e-10, f"{key} comparator")
            require(int(row["failures"]) == n * (1 - float(row["raw"])), f"{key} goals")
            if law == "stop":
                require(row["failures"] == row["timeouts"], f"{key} unexpected failure")
            require(
                int(row["worst_seed"]) - block * 100000 - 20000 in range(n),
                f"{key} seed",
            )
            for prefix, count in [("", n), ("validation_", valid)]:
                steps = int(row[prefix + "steps"])
                require(count <= steps <= count * 64, f"{key} horizon")
                if prefix + "starts" in row:
                    calls = int(row[prefix + "decisions"])
                    starts = int(row[prefix + "starts"])
                    inside = int(row[prefix + "option_steps"])
                    require(calls - starts + inside == steps, f"{key} work")
                    if arm == "f":
                        checks = int(row[prefix + "checks"])
                        breaks = int(row[prefix + "interrupts"])
                        require(calls + checks == steps + breaks, f"{key} control work")
                        require(
                            steps == int(review["p"][prefix + "steps"]),
                            f"{key} duration",
                        )
    require(int(review["f"]["ties"]) == 1024, f"{key} full review")
    require(float(review["p"]["validation_gain"]) == 0, f"{key} baseline")
    winner = max("plsr", key=lambda a: float(review[a]["validation_gain"]))
    require(all(r["selected"] == winner for r in review.values()), f"{key} choice")
    short = "l" if float(review["l"]["validation_gain"]) > 0 else "p"
    require(short == views["l"]["selected"], f"{key} short choice")
    return {**views, **review, "a": review[short], "v": review[winner]}


def diff(fit, pair):
    a, b = pair
    return fit[a] - fit[b]


def sign(value, tolerance=1e-10):
    return int(value > tolerance) - int(value < -tolerance)


def compare(fit, pair):
    return sign(diff(fit, pair), 1e-10 * (1 + abs(fit[pair[1]])))


def evaluate(values):
    counts = Counter(sign(x - MARGIN) for x in values.values())
    w, t, l = counts[1], counts[0], counts[-1]
    n = w + l
    prob = sum(comb(n, k) for k in range(w, n + 1)) / 2**n
    mean = fmean(values.values())
    worst = min(values, key=values.get)
    return {
        "mean": mean,
        "se": stdev(values.values()) / sqrt(len(values)),
        "above": w,
        "tied": t,
        "below": l,
        "p": prob,
        "worst_block": worst,
        "minimum": values[worst],
        "passed": int(mean > MARGIN and prob <= 0.05 / 4),
    }


def primary(panel, blocks, fits):
    detailed, summary = [], []
    for label, pair in PRIMARY.items():
        values = {}
        for block in blocks:
            means = {
                law: fmean(diff(fits[block, law, c], pair) for c in GATES)
                for law in LAWS
            }
            values[block] = means["fail"] - means["stop"]
            detailed.append(
                dict(
                    panel=panel,
                    contrast=label,
                    block=block,
                    **means,
                    difference=values[block],
                )
            )
        summary.append(dict(panel=panel, contrast=label, **evaluate(values)))
    return detailed, summary


def positions(panel, blocks, fits):
    for law, gate in product(LAWS, GATES):
        group = [fits[b, law, gate] for b in blocks]
        metrics = {"panel": panel, "law": law, "gate": gate}
        for pair in ("pg", "lw", "wg", "lp", "sp", "rl", "rp", "ap", "vp", "va"):
            metrics[pair] = fmean(diff(f, pair) for f in group)
            metrics[pair + "_losses"] = sum(compare(f, pair) < 0 for f in group)
        yield metrics


def costs(panel, blocks, fits):
    for law, arm in product(LAWS, "upgwlnsrfav"):
        group = [fits[b, law, c] for b, c in product(blocks, GATES)]
        rows = [fit[arm] for fit in group]
        val = {"a": "pl", "v": "plsr"}.get(arm, arm)
        validation = sum(int(f[a]["validation_steps"]) for f in group for a in val)
        fields = "steps decisions offers queries starts option_steps active checks interrupts failures timeouts"
        totals = {k: sum(int(r.get(k, 0)) for r in rows) for k in fields.split()}
        yield dict(
            panel=panel,
            law=law,
            arm=arm,
            fits=len(rows),
            train_steps=sum(int(f["p"]["train_steps"]) for f in group),
            validation_steps=validation,
            **totals,
        )


def write(root, name, rows):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: f"{v:.12g}" if isinstance(v, float) else v for k, v in row.items()}
        )
    save(root / (name + ".csv"), data.getvalue().encode())


def condense(key, fit):
    block, law, gate = key
    east = "".join(
        a for a in "wl" if fit[a]["active"] == "1024" and fit[a]["decisions"] == "1024"
    )
    row = {
        "block": block,
        "law": law,
        "gate": gate,
        **{a: fit[a]["j"] for a in ARMS_SCORED},
        **{a + "_gain": fit[a]["validation_gain"] for a in "lsr"},
        "a": fit["a"]["arm"],
        "v": fit["v"]["arm"],
        "train_steps": fit["p"]["train_steps"],
        "east": east,
    }
    for arm in "upr":
        for field in ("steps", "failures", "timeouts", "validation_steps"):
            row[f"{arm}_{field}"] = fit[arm][field]
    for field in (
        "checks",
        "interrupts",
        "se",
        "wins",
        "losses",
        "worst_seed",
        "worst_delta",
    ):
        row[f"r_{field}"] = fit["r"][field]
    return row


def read_fits(archive):
    with (archive / "fits.csv").open(newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = int(row["block"]), row["law"], int(row["gate"])
            require(key not in rows, f"duplicate fit {key}")
            scores = {a: float(row[a]) for a in ARMS_SCORED}
            require(all(0 <= x <= 1 for x in scores.values()), f"invalid return {key}")
            gains = {"p": 0.0, **{a: float(row[a + "_gain"]) for a in "lsr"}}
            require(all(isfinite(x) for x in gains.values()), f"invalid gain {key}")
            for label, menu in [("a", "pl"), ("v", "plsr")]:
                require(row[label] == max(menu, key=gains.get), f"invalid pick {key}")
            rows[key] = row
    blocks = [b for panel in PANELS.values() for b in panel]
    require(rows.keys() == set(product(blocks, LAWS, GATES)), "missing or extra fits")
    return rows


def rebuild(raw, archive):
    rows, work = [], []
    for panel, blocks in PANELS.items():
        views, review = (load(raw, study, blocks) for study in ARMS)
        fits = {k: validate(v, review[k], k) for k, v in views.items()}
        rows.extend(condense(k, fit) for k, fit in fits.items())
        work.extend(costs(panel, blocks, fits))
    write(archive, "fits", rows)
    write(archive, "costs", work)


def summarize(archive):
    rows = read_fits(archive)
    fits = {}
    for key, row in rows.items():
        fit = {a: float(row[a]) for a in ARMS_SCORED}
        fit.update({label: fit[row[label]] for label in "av"})
        fits[key] = fit
    details, results, gates = [], [], []
    for panel, blocks in PANELS.items():
        by_block, tests = primary(panel, blocks, fits)
        details.extend(by_block)
        results.extend(tests)
        gates.extend(positions(panel, blocks, fits))
    write(archive, "blocks", details)
    write(archive, "summary", results)
    write(archive, "positions", gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    if args.raw:
        rebuild(args.raw, args.archive)
    summarize(args.archive)
