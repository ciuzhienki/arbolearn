"""Reconstruct the honest and retrospective switches, upper bounds, and screening gates."""

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

import pilot as p
from pilot import BUDGETS, EPS, MODES, TASKS, require, text

REFERENCES = ("F", "B", "single", "final", "uniform", "H", "X", "P", "full")
BASE = ("task", "updates", "mode")


def opposite(x, y):
    return int((x > EPS and y < -EPS) or (x < -EPS and y > EPS))


def comparisons(data, selected):
    details = [
        (
            *BASE,
            "starts",
            "reference",
            "n",
            "A",
            "ref",
            "gain",
            "paired_se",
            "declines",
            "severe",
            "worst",
            "index",
        )
    ]
    diagnostic = [
        (
            *BASE,
            "use_B",
            "old_B",
            "exchange_changed",
            "wrong_anchor",
            "wrong_inside",
            "missed_inside",
            "switch_proxy_gain",
            "switch_prefix_gain",
            "switch_final_gain",
            "switch_inside_gain",
            "proxy_to_prefix",
            "last_added",
            "anchor_to_inside",
            "proxy_to_prefix_actions",
            "last_changed_actions",
            "headroom",
            "B_minus_F",
        )
    ]
    gains = defaultdict(list)
    for task, t, mode in itertools.product(TASKS, BUDGETS, MODES):
        f, b = p.pair(selected, task, t)
        samples = [data[task, t, mode, i] for i in range(p.N)]
        flags = [x[2][1][0] for x in samples]
        record = []
        for i, (anchors, inside, checks, diag) in enumerate(samples):
            prev, now = checks[0][0], checks[1][0]
            partner = flags[i ^ 1]
            ids = {
                "A": (f, b)[now],
                "F": f,
                "B": b,
                "H": (f, b)[prev],
                "X": (f, b)[partner],
                "final": 8,
                "uniform": 9,
                "single": selected[task, t, "single"],
                "P": selected[task, t, "P"],
                "full": 20,
            }
            for split, vals in (("anchor", anchors), ("inside", inside)):
                for name, j in ids.items():
                    gains[task, t, mode, split, name].append(vals[j])
            anchor = anchors[b] - anchors[f]
            test = inside[b] - inside[f]
            proxy, prefix, dx, dy = diag
            record.append(
                (
                    now,
                    prev,
                    now != partner,
                    now and anchor < -EPS,
                    now and test < -EPS,
                    not now and test > EPS,
                    now * proxy,
                    now * prefix,
                    now * anchor,
                    now * test,
                    opposite(proxy, prefix),
                    opposite(prefix, anchor),
                    opposite(anchor, test),
                    dx,
                    dy,
                    max(0.0, test),
                    test,
                )
            )
        totals = [
            sum(col) if j < 6 or 10 <= j < 15 else fmean(col)
            for j, col in enumerate(zip(*record, strict=True))
        ]
        diagnostic.append((task, t, mode, *totals))
        for split, ref in itertools.product(("anchor", "inside"), REFERENCES):
            own = gains[task, t, mode, split, "A"]
            other = gains[task, t, mode, split, ref]
            d = [a - b for a, b in zip(own, other, strict=True)]
            blocks = [(a + b) * 0.5 for a, b in zip(d[::2], d[1::2], strict=True)]
            details.append(
                (
                    task,
                    t,
                    mode,
                    split,
                    ref,
                    len(d),
                    fmean(own),
                    fmean(other),
                    fmean(d),
                    stdev(blocks) / math.sqrt(len(blocks)),
                    sum(x < -EPS for x in d),
                    sum(x <= -0.025 + EPS for x in d),
                    min(d),
                    d.index(min(d)),
                )
            )
    return gains, {"matrix.tsv": text(details), "diagnostic.tsv": text(diagnostic)}


def difference(rows, tasks, modes, name):
    points = []
    var = 0.0
    for task in tasks:
        cell = []
        for t, s in itertools.product(BUDGETS, modes):
            a = rows[task, t, s, "inside", "A"]
            b = rows[task, t, s, "inside", name]
            cell.append([x - y for x, y in zip(a, b, strict=True)])
        seed = list(map(fmean, zip(*cell, strict=True)))
        require(len(seed) == p.N, "incomplete seeds")
        pairs = list(map(fmean, zip(seed[::2], seed[1::2], strict=True)))
        points.append(fmean(pairs))
        var += stdev(pairs) ** 2 / len(pairs)
    return fmean(points), math.sqrt(var) / len(tasks)


def gates(rows):
    summaries = [("task", "mode", "reference", "gain", "paired_se")]
    gains = {}
    for tasks in (TASKS, *((x,) for x in TASKS)):
        label = "all" if len(tasks) == 2 else tasks[0]
        for modes in (MODES[:2], *((s,) for s in MODES)):
            for name in REFERENCES:
                value, se = difference(rows, tasks, modes, name)
                key = label, "".join(modes), name
                gains[key] = value
                summaries.append((*key, value, se))
    flags = [("criterion", "value", "pass")]
    for name in ("F", "single", "uniform", "H", "X"):
        value = gains["all", "SJ", name]
        flags.append((name, value, value > (0.0005 if name == "F" else 0.0)))
    for task in TASKS:
        value = gains[task, "SJ", "F"]
        flags.append((task, value, value > 0.0))
    local = gains["all", "L", "F"]
    flags.append(("local", local, local > -0.001))
    severe = sum(
        x - y <= -0.025 + EPS
        for task, t, s in itertools.product(TASKS, BUDGETS, MODES)
        for x, y in zip(
            rows[task, t, s, "inside", "A"],
            rows[task, t, s, "inside", "F"],
            strict=True,
        )
    )
    flags.append(("losses", severe, not severe))
    flags.append(
        (
            "advance",
            sum(ok for _, _, ok in flags[1:]),
            all(ok for _, _, ok in flags[1:]),
        )
    )
    return {"decision.tsv": text(flags), "overall.tsv": text(summaries)}


def audit(folder):
    require(
        {x.name for x in folder.iterdir()} == set(p.FILES), "missing or extra records"
    )
    info = json.loads((folder / "workflow.json").read_text())
    require(info["source"] == p.source() and info["workers"] == 1, "source mismatch")
    choices = {}
    clocks = [
        (
            "panel",
            "updates",
            "fits",
            "train",
            "proxy",
            "singles",
            "means",
            "planners",
            "fresh",
            "old",
            "audit",
            "samples",
        )
    ]
    payload = []
    for panel, root in p.roots().items():
        timers = []
        values, digest = p.decode(folder, panel, root, choices, timers)
        require(
            info[panel]["payload"] == digest and info[panel]["jobs"] == len(timers),
            "different payload",
        )
        payload.append(f"{digest}  {panel}\n")
        seconds = [sum(col) / 1e9 for col in zip(*timers, strict=True)]
        for j, t in enumerate(BUDGETS):
            clocks.append(
                (
                    panel,
                    t,
                    len(timers),
                    *seconds[8 * j : 8 * j + 8],
                    seconds[-1] if j else "-",
                )
            )
        if panel == "development":
            choices, selected = p.tune(values)
            lock = folder / "selected.tsv"
            require(
                lock.read_text() == selected and p.digest(lock) == info["selection"],
                "selection drift",
            )
    gains, matrix = comparisons(values, choices)
    return {
        "selected.tsv": selected,
        "costs.tsv": text(clocks),
        "payload.sha256": "".join(payload),
        **matrix,
        **gates(gains),
    }


def review(folder, freeze=False, retrained=False):
    require(not (freeze and retrained), "conflicting modes")
    lock = p.HERE / "records.sha256"
    if not freeze and not retrained:
        require(lock.read_text() == p.manifest(folder, p.FILES), "archive mismatch")
    results = audit(folder)
    if freeze:
        with lock.open("x") as f:
            f.write(p.manifest(folder, p.FILES))
    for name, contents in results.items():
        path = p.HERE / name
        if freeze:
            with path.open("x") as f:
                f.write(contents)
        if name != "costs.tsv" or not retrained:
            require(contents == path.read_text(), f"changed {name}")
    print(results["decision.tsv"], end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    review(args.records, args.freeze, args.retrained)
