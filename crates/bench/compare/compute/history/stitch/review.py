# usage: python3 -BS review.py --records DIRECTORY [--build BUILD] [--retrained]
"""Check the original study or replay it on fresh paths. Never skip an expected panel."""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from analysis import comparison
from design import HERE, HORIZON, PANELS, TASKS, digest, jobs, opening, require
from run import launch, observe, paths

ROOT = HERE.parents[5]
TIMERS = (
    "init_ns online_ns join_ns frozen_ns update_ns export_ns last_ns mean_ns check_ns"
)


def sources():
    for name in ("source.sha256", "rust.sha256"):
        entries = (HERE / name).read_text().splitlines()
        require(entries, "empty inventory")
        for line in entries:
            expected, key = line.split("  ", 1)
            require(digest(ROOT / key) == expected, key)
    rows = (HERE / "lock.tsv").read_text().splitlines()[1:]
    hashes = {f: sha for _, f, sha in (r.split() for r in rows)}
    require(
        set(hashes) == {"source.sha256", "rust.sha256", "seeds.sha256", "worker"},
        "lock",
    )
    for key in hashes.keys() - {"worker"}:
        require(digest(HERE / key) == hashes[key], key)
    return hashes["worker"]


def render(rows):
    def cell(x):
        if isinstance(x, float):
            require(math.isfinite(x), "aggregate")
            return f"{x:.12g}"
        return str(x)

    return "".join("\t".join(map(cell, row)) + "\n" for row in rows)


def headers():
    return {
        "selection": "task batch method period rate readout mean selected selected_at_1",
        "screen": "task batch control early late mean se any_severe worst useful safe required",
        "policies": "stage task batch steps region method histories mean first regret hits ranking gap_error shortfall misses",
        "pairs": "stage task batch steps region method control n mean se losses severe worst bottom2 a b lower passed",
        "panels": "stage task histories draws fits rows copies online_inputs target_inputs workers peak_child_kib wall_s child_s parent_s audit_s count48_s plan48_s count96_s plan96_s sample_ns layout96_ns "
        + TIMERS,
        "costs": "stage task batch steps method online_calls online_inputs target_calls target_inputs copies matched live layout96_ns "
        + TIMERS,
        "witnesses": "stage task batch configuration max_error clipped checked",
    }


def stats(panel, task, items, info, report):
    models = []
    layout = sample = 0
    for row, checked in items:
        sample += row["ns"][0]
        layout += sum(t for t, _ in row["ns"][1])
        for density, fits in checked.items():
            for key, entry in fits.items():
                models.append(entry)
                if entry[4]:
                    report["witnesses"].append((panel, task, density, key, *entry[2:5]))
    n = len(items)
    keys = (
        "workers",
        "peak_kib",
        "wall_ns",
        "children_ns",
        "parent_ns",
        "check_ns",
        "planner_ns",
    )
    require(
        all(type(info[k]) is int and info[k] > 0 for k in keys[:-1]), "receipt clocks"
    )
    require(
        0 < info["workers"] <= 16
        and len(info["planner_ns"]) == 4
        and all(
            type(x) is int and x >= 0 and (x > 0) == (panel != "development")
            for x in info["planner_ns"]
        ),
        "work budget",
    )
    per_fit = 96 * 30 * HORIZON[task]
    totals = [sum(x) for x in zip(*(m[5][-1] for m in models), strict=True)]
    traffic = [sum(m[1][-1][i] for m in models) for i in (4, 1, 3)]
    report["panels"].append(
        (
            panel,
            task,
            n,
            per_fit * n,
            len(models),
            per_fit * len(models),
            *traffic,
            info["workers"],
            info["peak_kib"],
            *(info[k] / 1e9 for k in keys[2:-1]),
            *(x / 1e9 for x in info["planner_ns"]),
            sample,
            layout,
            *totals,
        )
    )


def combine(outcomes, prices, part, results, costs):
    for k, rows in results.items():
        outcomes[part][k].extend(rows)
    for k, rows in costs.items():
        prices[part][k].extend(rows)


def summaries(report, stage, outcomes, costs):
    for key, rows in sorted(outcomes.items()):
        report["policies"].append(
            (
                stage,
                *key,
                len(rows),
                *(st.fmean(x) for x in list(zip(*rows, strict=True))[:-1]),
                sum(v[-1] for v in rows),
            )
        )
    for key, rows in sorted(costs.items()):
        report["costs"].append(
            (stage, *key, *(st.fmean(x) for x in zip(*rows, strict=True)))
        )
    for row in comparison(outcomes):
        report["pairs"].append((stage, *row))


def analyze(records, worker, retrained):
    report = {k: [v.split()] for k, v in headers().items()}
    files = []
    observations = []
    seen = set()
    prior = ""
    choices = {}
    proceed = True
    outcomes = {k: defaultdict(list) for k in ("screen", "test")}
    prices = {k: defaultdict(list) for k in outcomes}
    first = None
    for panel in PANELS:
        if not proceed:
            break
        bases = opening(panel, seen)
        for task in TASKS:
            raw, receipt = paths(records, panel, task)
            files.extend([raw, receipt])
            info = json.loads(receipt.read_bytes())
            first = first or info["worker"]
            require(
                info["worker"] == first and (retrained or first == worker), "worker"
            )
            require(
                info["data"] == digest(raw) and info["previous"] == prior,
                "receipt chain",
            )
            prior = digest(receipt)
            fixed = choices.get(task, {})
            requests = jobs(panel, bases[task], task, fixed)
            signature, details, checked, results, costs, _ = observe(
                raw, requests, panel, task, bases[task], fixed
            )
            require(
                all(info[k] == v for k, v in signature.items()),
                "observations or selected arms",
            )
            stats(panel, task, checked, info, report)
            observations.append(f"{signature['observations']}  {panel}-{task}\n")
            if panel == "development":
                report["selection"].extend(details)
                choices[task] = signature["choices"]
            elif panel == "screen":
                proceed = proceed and signature["advance"] is True
                report["screen"].extend(details)
            if panel in ("screen", "a", "b"):
                combine(
                    outcomes,
                    prices,
                    "screen" if panel == "screen" else "test",
                    results,
                    costs,
                )
    require(set(records.iterdir()) == set(files), "record membership")
    for part, pooled in outcomes.items():
        if pooled:
            summaries(report, part, pooled, prices[part])
    outputs = {f"{key}.tsv": render(rows) for key, rows in report.items()}
    outputs["observations.sha256"] = "".join(observations)
    outputs["records.sha256"] = "".join(
        f"{digest(p)}  {p.name}\n" for p in sorted(files)
    )
    return outputs, proceed


def check(options):
    worker = sources()
    again = bool(options.build or options.retrained)
    require(not (options.write and again), "fresh training cannot change receipts")
    if options.build:
        require(
            (options.build / "rust.sha256").read_bytes()
            == (HERE / "rust.sha256").read_bytes(),
            "build",
        )
        launch(options.build / "worker", options.records, options.workers)
    if not (options.write or again):
        for entry in (HERE / "records.sha256").read_text().splitlines():
            sha, name = entry.split()
            require(digest(options.records / name) == sha, name)
    output, advanced = analyze(options.records, worker, again)
    for name, body in output.items():
        if again and name in ("records.sha256", "panels.tsv", "costs.tsv"):
            continue
        path = HERE / name
        if options.write:
            with path.open("x") as f:
                f.write(body)
        else:
            require(path.read_text() == body, name)
    print("verified", "all panels" if advanced else "development stop")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--build", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--retrained", action="store_true")
    p.add_argument("--write", action="store_true")
    check(p.parse_args())
