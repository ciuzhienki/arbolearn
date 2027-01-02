"""Check archived trajectories or deterministic retraining against the complete screen."""

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

import memory as m
from targets import EPS, require, text

KEY = ("task", "visible", "updates")
CONTROLS = {"F": range(8), "C": [7], "M": [8], "A": [9], "K": range(8)}


def tune(data):
    selected = {}
    rows = [(*KEY, "mode", "control", "memory", "readout", "return")]
    for key in m.KEYS:
        for name, arms in CONTROLS.items():
            for mode in m.MODES if name == "K" else ("both",):
                means = {}
                for i, a in itertools.product(arms, range(8)):
                    modes = m.MODES if mode == "both" else (mode,)
                    samples = [data[*key, s, i, a] for s in modes]
                    require(
                        all(len(x) == m.N for x in samples), "insufficient development"
                    )
                    means[i, a] = fmean(map(fmean, samples))
                best = max(means.values())
                winner = min(x for x, val in means.items() if best - val <= EPS)
                selected[*key, mode, name] = winner
                i, a = winner
                rows.append((*key, mode, name, m.ARMS[i], m.READOUTS[a], means[winner]))
    return selected, text(rows)


def differences(data, selected):
    changes = {}
    details = [
        (
            *KEY,
            "mode",
            "reference",
            "A",
            "reference_return",
            "mean",
            "sd",
            "n",
            "declines",
            "severe",
            "worst",
            "index",
        )
    ]
    for key, mode in itertools.product(m.KEYS, m.MODES):

        def sample(name, key=key, mode=mode):
            i, a = selected[*key, mode if name == "K" else "both", name]
            return data[*key, mode, i, a]

        own = sample("A")
        for name in ("F", "C", "M", "K"):
            ref = sample(name)
            d = [x - y for x, y in zip(own, ref, strict=True)]
            require(len(d) == m.N, "incomplete comparison")
            changes[*key, mode, name] = d
            details.append(
                (
                    *key,
                    mode,
                    name,
                    fmean(own),
                    fmean(ref),
                    fmean(d),
                    stdev(d),
                    len(d),
                    sum(x < -EPS for x in d),
                    sum(x <= -0.025 + EPS for x in d),
                    min(d),
                    d.index(min(d)),
                )
            )
    return changes, text(details)


def aggregate(changes, keys, modes, name):
    strata = defaultdict(list)
    for key in keys:
        for mode in modes:
            strata[key[0]].append(changes[*key, mode, name])
    means = []
    variance = 0.0
    for cells in strata.values():
        paired = list(map(fmean, zip(*cells, strict=True)))
        means.append(fmean(paired))
        variance += stdev(paired) ** 2 / len(paired)
    return fmean(means), math.sqrt(variance) / len(means)


def screen(changes):
    mixed = [("task", "visible", "updates", "A-F", "paired_se")]
    cells = []
    for key in m.KEYS:
        delta, se = aggregate(changes, [key], m.MODES, "F")
        cells.append(delta)
        mixed.append((*key, delta, se))
    task_means = {}
    for task in m.TASKS:
        keys = [k for k in m.KEYS if k[0] == task]
        delta, se = aggregate(changes, keys, m.MODES, "F")
        task_means[task] = delta
        mixed.append((task, "all", "all", delta, se))
    summary = [("mode", "reference", "mean", "paired_se")]
    totals = {}
    for mode, name in itertools.product(("both", *m.MODES), ("F", "C", "M", "K")):
        modes = m.MODES if mode == "both" else (mode,)
        delta, se = aggregate(changes, m.KEYS, modes, name)
        summary.append((mode, name, delta, se))
        totals[mode, name] = delta
    gates = [
        ("overall_F", totals["both", "F"], totals["both", "F"] > 0.0005),
        (
            "cells_F",
            sum(x > 0.0005 for x in cells),
            sum(x > 0.0005 for x in cells) >= 4,
        ),
        ("tasks_F", min(task_means.values()), min(task_means.values()) > 0),
        ("overall_M", totals["both", "M"], totals["both", "M"] > 0),
        ("stable_C", totals["stable", "C"], totals["stable", "C"] > -0.001),
    ]
    result = "advance" if all(ok for _, _, ok in gates) else "stop"
    return {
        "overall.tsv": text(summary),
        "mixed.tsv": text(mixed),
        "decision.tsv": text(
            [
                ("criterion", "value", "pass"),
                *gates,
                ("decision", result, result == "advance"),
            ]
        ),
    }


def timings(panels):
    rows = [
        (
            "panel",
            "visible",
            "updates",
            "memory",
            "n",
            "train_median_ms",
            "train_s",
            "means_s",
            "infer_s",
        )
    ]
    stages = [("panel", "stage", "calls", "seconds")]
    for panel, ticks in panels.items():
        for stage in ("samples", "mask"):
            stages.append((panel, stage, len(ticks[stage]), sum(ticks[stage]) / 1e9))
        for v, t, i in itertools.product(m.MASKS, m.BUDGETS, range(len(m.ARMS))):
            x = ticks[v, t, i]
            train = [r[0] for r in x]
            if t == 672:
                require(
                    all(r[0] >= s[0] for r, s in zip(x, ticks[v, 336, i], strict=True)),
                    "noncumulative clocks",
                )
            rows.append(
                (
                    panel,
                    v,
                    t,
                    m.ARMS[i],
                    len(x),
                    median(train) / 1e6,
                    sum(train) / 1e9,
                    sum(sum(r[2::2]) for r in x) / 1e9,
                    sum(sum(r[1::2]) for r in x) / 1e9,
                )
            )
    return {"costs.tsv": text(rows), "sampling.tsv": text(stages)}


def inspect(folder, retrained):
    require(
        {p.name for p in folder.iterdir()} == set(m.FILES),
        "incomplete or extra records",
    )
    info = json.loads((folder / "environment.json").read_text())
    require(info["source"] == m.source() and info["workers"] == 2, "wrong source")
    lock = m.HERE / "records.sha256"
    if not retrained and lock.exists():
        require(lock.read_text() == m.manifest(folder, m.FILES), "archive mismatch")
    clocks = {}
    bodies = []
    for panel, root in m.roots().items():
        data, traces, clocks[panel], digest = m.decode(folder, panel, root)
        require(info[panel]["payload"] == digest, "wrong payload")
        bodies.append(f"{digest}  {panel}\n")
        if panel == "development":
            selected, rows = tune(data)
            path = folder / "selected.tsv"
            require(
                path.read_text() == rows and m.digest(path) == info["selection"],
                "selection drift",
            )
    delta, details = differences(data, selected)
    evidence = [
        ("task", "visible", "mode", "n", "before", "after28", "after336", "after672")
    ]
    for key, vals in traces.items():
        evidence.append((*key, len(vals), *map(fmean, zip(*vals, strict=True))))
    return {
        **screen(delta),
        **timings(clocks),
        "selected.tsv": rows,
        "results.tsv": details,
        "evidence.tsv": text(evidence),
        "payload.sha256": "".join(bodies),
    }


def review(folder, retrained=False, freeze=False):
    require(not (retrained and freeze), "cannot freeze a replay")
    outputs = inspect(folder, retrained)
    lock = m.HERE / "records.sha256"
    if freeze:
        with lock.open("x") as f:
            f.write(m.manifest(folder, m.FILES))
    require(lock.is_file(), "missing archive lock")
    for name, content in outputs.items():
        path = m.HERE / name
        if freeze:
            with path.open("x") as f:
                f.write(content)
        if not retrained or name not in {"costs.tsv", "sampling.tsv"}:
            require(path.read_text() == content, f"stale {name}")
    print(outputs["decision.tsv"], end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    review(args.records, args.retrained, args.freeze)
