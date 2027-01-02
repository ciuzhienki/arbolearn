"""Post hoc comparison of the recorded uniform average of U with fixed alternatives."""

import argparse
import csv
import gzip
import hashlib
import math
import statistics as st
from pathlib import Path

from analysis import error
from design import (
    HERE,
    RATES,
    STOPS,
    TASKS,
    choose,
    manifest,
    match,
    observations,
    opening,
    oracle,
    order,
    require,
    training,
)
from packets import command, read
from review import FILES, frozen_times, locked, render


def calibration(task):
    with (HERE / "selection.tsv").open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["task"] == task]
    grid = {}
    for r in rows:
        code = (
            2
            + 8 * (r["loss"] == "huber")
            + 4 * (r["period"] == "14")
            + RATES.index(float(r["rate"]))
        )
        grid[code, r["read"]] = float(r["value"])
    picks = choose(grid)
    with (HERE / "calibration.tsv").open() as f:
        item = next(r for r in csv.DictReader(f, delimiter="\t") if r["task"] == task)
    require(item["adam"] == "".join(map(str, picks["A"])), "overall winner")
    return picks, float(item["fraction"])


def saved(records, panel, task, keys, picks, fraction, dates):
    raw = gzip.decompress((records / f"{panel}-{task}.txt.gz").read_bytes())
    lines = iter(item.split() for item in raw.decode("ascii").splitlines())
    signature = hashlib.sha256(command(task, keys, picks, fraction, dates).encode())
    rows = []
    for idx, stream in enumerate(keys):
        check, row = read(lines, order(idx, picks), dates, fraction, signature)
        if panel == "screen":
            row.planner = observations(task, stream, check, False)[1]
        rows.append(row)
    require(next(lines, None) is None, "surplus rows")
    wanted = f"{signature.hexdigest()}  {panel}-{task}"
    require(
        wanted in (HERE / "observations.sha256").read_text().splitlines(),
        "observation digest",
    )
    return rows


def value(q, truth):
    decisions = oracle.score(q, truth).actions
    return math.fsum(oracle.start_values(decisions, truth)) / len(decisions)


def comparison(records):
    locked()
    require(
        (HERE / "records.sha256").read_text() == manifest(records, FILES),
        "archive hash",
    )
    keys = opening()
    times = frozen_times()
    header = "task basis stop control um_steps control_steps um_ns control_ns um_return control_return difference se losses severe severe_reverse worst severe_at_either severe_reverse_at_either pooled pooled_se"
    summary = [header.split()]
    for task in TASKS:
        picks, fraction = calibration(task)
        dev = saved(
            records,
            "development",
            task,
            keys["development", task],
            {},
            1.0,
            list(STOPS),
        )
        dates = sorted(
            set(STOPS) | {int(t) for stop in STOPS for t in times[task, stop][1:]}
        )
        for stop in STOPS:
            # Retain the old dates. Verify mean maintenance fits the same budget.
            adjusted = match(dev, stop, dict(picks, U=picks["UM"]))
            require(
                tuple(adjusted) == times[task, stop],
                "different timing window with averaging",
            )
        rows = saved(
            records, "screen", task, keys["screen", task], picks, fraction, dates
        )
        truth = oracle.table(task, "inside")
        for basis, controls in [("draws", ("A", "square", "U", "P")), ("time", ("A",))]:
            for name in controls:
                means = []
                for stop in STOPS:
                    _, _, t_u, t_a = times[task, stop]
                    if basis == "draws":
                        t_u = t_a = stop
                    scores = []
                    ns = []
                    for label, t in (("UM", t_u), (name, t_a)):
                        if label == "P":
                            qs = [r.planner[t] for r in rows]
                            ns.append("")
                        else:
                            key = picks[label]
                            qs = [r.values[key[0], t, key[1]] for r in rows]
                            ns.append(st.median(training(r, t, key)[-1] for r in rows))
                        scores.append([value(q, truth) for q in qs])
                    d = [x - y for x, y in zip(*scores)]
                    means.append(d)
                    summary.append(
                        (
                            task,
                            basis,
                            stop,
                            name,
                            t_u,
                            t_a,
                            *ns,
                            *(st.fmean(v) for v in scores),
                            st.fmean(d),
                            error(d),
                            sum(v < -1e-10 for v in d),
                            sum(v <= -0.025 for v in d),
                            sum(v >= 0.025 for v in d),
                            min(d),
                        )
                    )
                both = list(zip(*means, strict=True))
                pooled = [(a + b) / 2 for a, b in both]
                for index in (-2, -1):
                    summary[index] += (
                        sum(min(d) <= -0.025 for d in both),
                        sum(max(d) >= 0.025 for d in both),
                        st.fmean(pooled),
                        error(pooled),
                    )
    return render(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    print(comparison(parser.parse_args().records), end="")
