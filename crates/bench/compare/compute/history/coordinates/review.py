# usage: python3 -BS review.py --records DIRECTORY [--build BUILD] [--retrained]
"""Verify every input and recompute paired policy and cost tables."""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from capture import HERE, jobs, launch, review, seeds, tune
from coordinates import (
    ARMS,
    CANDIDATES,
    EPS,
    GAMMA,
    HIDDEN,
    PANELS,
    RATES,
    STOPS,
    TASKS,
    UNITS,
    anchors,
    backward,
    digest,
    greedy,
    metrics,
    require,
    table,
)

ROOT = HERE.parents[5]
READS = ("chosen", "fixed_U", "fixed_L")
COSTS = ("initialize", "transform", "update", "weights", "last", "uniform", "verify")


def text(rows):
    def field(x):
        if isinstance(x, float):
            require(math.isfinite(x), "nonfinite result")
            return f"{x:.12g}"
        return str(x)

    return "".join("\t".join(map(field, row)) + "\n" for row in rows)


def means(values):
    return tuple(st.fmean(xs) for xs in zip(*values, strict=True))


def contrast(left, right, primary=None):
    diff = [x - y for x, y in zip(left, right, strict=True)]
    n = PANELS["a"]
    require(len(diff) == 2 * n, "panel size")
    a, b = st.fmean(diff[:n]), st.fmean(diff[n:])
    delta = st.fmean(diff)
    lower = delta - 3 * st.stdev(diff) / math.sqrt(len(diff))
    passed = False
    if primary == "worst":
        passed = delta >= 0.0005 and lower > 0 and min(a, b) > 0
    elif primary == "O":
        passed = lower > -0.0025
    return (
        a,
        b,
        delta,
        sum(v < -EPS for v in diff),
        sum(v <= -0.025 for v in diff),
        min(diff),
        st.fmean(sorted(diff)[:2]),
        lower if primary else "",
        int(passed) if primary else "",
    )


def measure(row, evidence, selected, results, costs):
    outputs, keys, counts, timers, _ = evidence
    args = row["args"]
    task = args[4]
    gamma = GAMMA[task]
    for group, xs, sl in (
        ("gap", HIDDEN, slice(90, None)),
        ("seen", anchors(int(args[2])), slice(0, 90)),
    ):
        laws = table(task, xs)
        v, q = backward(laws, gamma)
        best = st.fmean(v)
        for j, stop in enumerate(STOPS):
            baseline = {}
            for i, arm in enumerate(ARMS):
                chosen = selected[task][arm]
                for mode, (rate, head) in zip(
                    READS, (chosen, (1, 1), (1, 0)), strict=True
                ):
                    pred = outputs[arm, rate][j][head][sl]
                    actions = greedy(pred)
                    reference = baseline.setdefault((mode, arm[0]), actions)
                    moved = st.fmean(
                        x != y for x, y in zip(actions, reference, strict=True)
                    )
                    if arm[0] == "C":
                        require(moved == 0, "projected action invariance")
                    values = metrics(laws, gamma, best, q, pred, keys[i])
                    results[task, stop, group, mode, arm].append((*values, moved, best))
                    if group == "gap" and mode == "chosen":
                        clocks = timers[arm, rate][j]
                        prefix = row["ns"][0][1][i][0]
                        costs[task, stop, arm].append((prefix, *clocks, counts[i]))


def summarize(results, costs):
    metrics_rows = [
        [
            "task",
            "steps",
            "set",
            "selection",
            "arm",
            "return",
            "first",
            "regret",
            "hits",
            "ranking",
            "gap_error",
            "misses",
            "changed_share",
            "optimum",
        ]
    ]
    pairs = [
        [
            "task",
            "steps",
            "selection",
            "control",
            "case",
            "a",
            "b",
            "delta",
            "losses",
            "severe",
            "minimum",
            "bottom2",
            "lower",
            "pass",
            "worst_mean_delta",
            "any_severe",
        ]
    ]
    spans = [
        [
            "task",
            "steps",
            "arm",
            "prefix_ns",
            *(f"{k}_ns" for k in COSTS),
            "exceeded_after_24_to_192",
        ]
    ]
    for (task, t, group, mode, arm), values in results.items():
        line = list(means(values))
        line[6] = sum(r[6] for r in values)
        metrics_rows.append((task, t, group, mode, arm, *line))
    for key, rows in costs.items():
        spans.append((*key, *means(rows)))
    for task in TASKS:
        for t in STOPS:
            for mode in READS:

                def returns(method, task=task, t=t, mode=mode):
                    return {
                        u: [x[0] for x in results[task, t, "gap", mode, method + u]]
                        for u in UNITS
                    }

                for control in "ABD":
                    left, right = returns("C"), returns(control)
                    sensitivity = min(map(st.fmean, left.values())) - min(
                        map(st.fmean, right.values())
                    )
                    union = sum(
                        any(x - y <= -0.025 for x, y in zip(l, r, strict=True))
                        for l, r in zip(
                            zip(*left.values(), strict=True),
                            zip(*right.values(), strict=True),
                            strict=True,
                        )
                    )
                    for v in (left, right):
                        v["worst"] = list(map(min, zip(*v.values(), strict=True)))
                    for case in left:
                        primary = (
                            case
                            if case in ("worst", "O")
                            and mode == "chosen"
                            and control in "AB"
                            else None
                        )
                        out = contrast(left[case], right[case], primary)
                        extra = (sensitivity, union) if case == "worst" else ("", "")
                        pairs.append((task, t, mode, control, case, *out, *extra))
    require(sum(r[-3] != "" for r in pairs[1:]) == 16, "comparison family")
    return {"policies.tsv": metrics_rows, "pairs.tsv": pairs, "costs.tsv": spans}


def verify_sources():
    for name in ("rust.sha256", "source.sha256"):
        lines = (HERE / name).read_text().splitlines()
        require(lines, "missing inputs")
        for line in lines:
            expected, rel = line.split("  ", 1)
            require(digest(ROOT / rel) == expected, rel)
    rows = (HERE / "lock.tsv").read_text().splitlines()[1:]
    lock = {f: sha for stamp, f, sha in (line.split() for line in rows)}
    require(
        set(lock) == {"rust.sha256", "source.sha256", "seeds.sha256", "worker"}, "lock"
    )
    for key in lock.keys() - {"worker"}:
        require(lock[key] == digest(HERE / key), key)
    return lock["worker"]


def report(records, worker, retrained=False):
    seen = set()
    observed = []
    stats = [
        [
            "panel",
            "histories",
            "fits",
            "updates",
            "reads_error",
            "peak_child_kib",
            "wall_s",
            "workers",
            "child_s",
            "parent_s",
            "check_s",
            "sample_ns",
            "prefix_ns",
            "evidence_ns",
            *(f"{k}_ns" for k in COSTS),
        ]
    ]
    selected = {}
    previous = ""
    results = defaultdict(list)
    costs = defaultdict(list)
    initial = None
    for panel in PANELS:
        bases = seeds(panel, seen)
        path = records / f"{panel}.json"
        raw = records / f"{panel}.jsonl.gz"
        info = json.loads(path.read_bytes())
        initial = initial or info["worker"]
        require(
            info["worker"] == initial and (retrained or info["worker"] == worker),
            "worker digest",
        )
        require(
            info["file"] == digest(raw) and info["previous"] == previous,
            "panel sequence",
        )
        previous = digest(path)
        rows, sha = review(raw, jobs(panel, bases, selected))
        require(info["observations"] == sha, "observation digest")
        observed.append(f"{sha}  {panel}\n")
        if panel == "development":
            selected, grid = tune(rows, bases)
            choices = [
                [
                    "task",
                    "arm",
                    *(RATES[r] + "LU"[j] for r, j in CANDIDATES),
                    "rate",
                    "read",
                ]
            ]
            for task, arm, *values, rate, head in grid:
                choices.append([task, arm, *values, RATES[rate], "LU"[head]])
        elif panel in ("a", "b"):
            for row, evidence in rows:
                measure(row, evidence, selected, results, costs)
        require(info["selected"] == selected, "locked selections")
        require(
            all(
                0 < info[k] < 10**15
                for k in (
                    "wall_ns",
                    "children_ns",
                    "parent_ns",
                    "review_ns",
                    "process_max_child_kib",
                    "workers",
                )
            ),
            "runtime",
        )
        final = [w[-1] for row, _ in rows for w in row["ns"][1]]
        prep = [x for row, _ in rows for x in row["ns"][0][1]]
        totals = [sum(v) for v in zip(*final, strict=True)]
        stats.append(
            [
                panel,
                len(rows),
                len(final),
                192 * len(final),
                max(v[-1] for _, v in rows),
                info["process_max_child_kib"],
                info["wall_ns"] / 1e9,
                info["workers"],
                info["children_ns"] / 1e9,
                info["parent_ns"] / 1e9,
                info["review_ns"] / 1e9,
                sum(row["ns"][0][0] for row, _ in rows),
                sum(x[0] for x in prep),
                sum(x[1] for x in prep),
                *totals,
            ]
        )
    return {
        "observations.sha256": "".join(observed),
        "selection.tsv": text(choices),
        "panels.tsv": text(stats),
        **{k: text(v) for k, v in summarize(results, costs).items()},
    }


def main(options):
    worker = verify_sources()
    records = options.records
    again = options.retrained or bool(options.build)
    if options.build:
        require(
            (options.build / "rust.sha256").read_bytes()
            == (HERE / "rust.sha256").read_bytes(),
            "build inventory",
        )
        launch(options.build / "worker", records, options.workers)
    require(
        not (options.write and again), "cannot overwrite frozen evidence during replay"
    )
    names = sorted(f"{p}.{ext}" for p in PANELS for ext in ("json", "jsonl.gz"))
    require(sorted(p.name for p in records.iterdir()) == names, "archive membership")
    receipt = "".join(f"{digest(records / n)}  {n}\n" for n in names)
    if not (options.write or again):
        require((HERE / "records.sha256").read_text() == receipt, "original archive")
    tables = report(records, worker, again)
    if not again:
        tables["records.sha256"] = receipt
    for name, body in tables.items():
        if again and name in ("panels.tsv", "costs.tsv"):
            continue
        target = HERE / name
        if options.write:
            with target.open("x") as f:
                f.write(body)
        else:
            require(target.read_text() == body, name)
    print("verified", len(names), "files and all deterministic observations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--build", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--retrained", action="store_true")
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
