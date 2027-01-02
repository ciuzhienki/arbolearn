# usage: python3 -BS review.py --records DIR [--all] [--write]
"""Recompute compact experiment tables from archived records. No training."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median, stdev

import fingerprints
import records
from design import (
    ARMS,
    CELLS,
    TARGETS,
    TOL,
    differences,
    mean,
    rate,
    require,
)


def value(item):
    if item is None:
        return "-"
    if isinstance(item, float):
        return f"{item:.8f}"
    return str(item)


class Table:
    def __init__(self, header):
        self.width = len(header.split())
        self.lines = [header.replace(" ", "\t")]

    def add(self, *items):
        require(len(items) == self.width, "incorrect table width")
        self.lines.append("\t".join(map(value, items)))

    def render(self):
        return "\n".join(self.lines) + "\n"


def tuning(table, phase, runs, selected):
    active = set(selected.values())
    all_reads = {k for r in runs for k in r["cost"]}
    armkey = lambda k: (ARMS.index(k[0]), k[1], k[2])
    for key in sorted(all_reads, key=armkey):
        method, _, read = key
        scored = [r for r in runs if key in r["cost"]]
        cells = [
            mean(r["scores"][key, cell, "ordinary"]["return"] for r in scored)
            for cell in CELLS
        ]
        table.add(
            phase,
            method,
            rate(key),
            read,
            len(scored),
            int(key in active),
            median(r["cost"][key] for r in scored),
            median(r["free"][key] for r in scored),
            median(r["cost"][selected["Y"]] / r["free"][key] for r in scored)
            if selected
            else None,
            *cells,
            mean(cells),
        )


def methods(summary, contrasts, phase, runs, selected):
    if not selected or not all(set(selected.values()) <= set(r["cost"]) for r in runs):
        return
    y = selected["Y"]
    for label, key in selected.items():
        for target in TARGETS:
            for cell in CELLS:
                rows = [r["scores"][key, cell, target] for r in runs]
                means = [
                    mean(r[m] for r in rows) if m in rows[0] else None
                    for m in (
                        "return",
                        "success",
                        "escape",
                        "timeout",
                        "steps",
                        "thrust",
                        "hit",
                        "regret",
                    )
                ]
                summary.add(
                    phase,
                    label,
                    key[0],
                    rate(key),
                    key[2],
                    target,
                    cell,
                    len(rows),
                    *means,
                )
                if key == y:
                    continue
                diff = differences(runs, y, key, cell, target)
                contrasts.add(
                    phase,
                    label,
                    target,
                    cell,
                    len(diff),
                    mean(diff),
                    stdev(diff),
                    sum(d > TOL for d in diff),
                    sum(d < -TOL for d in diff),
                    sum(d <= -0.025 for d in diff),
                    min(diff),
                )


def accounting(costs, reads, totals, phase, runs, selected):
    fields = defaultdict(list)
    for r in runs:
        attempts = set(r["spec"]) | set(r["failed"])
        for arm in ARMS:
            fields[arm].extend((r, k) for k in sorted(attempts) if k[0] == arm)
    for arm, attempts in fields.items():
        hits = [(r, k) for r, k in attempts if k in r["spec"]]
        steps = sum(r["steps"] for r, k in hits)
        projects = sum(r["inputs"][1] for r, k in hits) * (
            2 if arm in ("H50", "H100", "Soft") else 1
        )
        totals_ns = [sum(r["spec"][k][i] for r, k in hits) for i in range(5)]
        losses = sum(r["spec"][k][5] for r, k in hits)
        actions = sum(
            v[0]
            for r, k in hits
            for (method, _, _), v in r["calls"].items()
            if k == method
        )
        failed = sum(r["failed"].get(k, 0) for r, k in attempts)
        costs.add(
            phase,
            arm,
            len(attempts),
            len(hits),
            steps,
            steps * 64,
            projects,
            actions,
            *totals_ns,
            failed,
            losses / steps if steps else None,
        )
    for name, key in selected.items():
        if not all(set(selected.values()) <= set(r["cost"]) for r in runs):
            break
        y = selected["Y"]
        amounts = [r["cost"][key] for r in runs]
        free = [r["free"][key] for r in runs]
        vector = {
            "Y": 2,
            "SGD": 1,
            "Momentum": 2,
            "H1": 3,
            "H50": 4,
            "H100": 4,
            "Soft": 4,
        }[key[0]]
        vector += int(key[2] != "L" and key[0] != "Y")
        calls = [r["calls"][key[:2], cell, key[2]] for r in runs for cell in CELLS]
        reads.add(
            phase,
            name,
            vector * 195 * 4,
            median(amounts),
            median(free),
            median(r["cost"][y] / r["cost"][key] for r in runs),
            median(r["cost"][y] / r["free"][key] for r in runs),
            sum(x[0] for x in calls),
            sum(x[1] for x in calls),
        )
    costs_shared = [sum(r["inputs"][i] for r in runs) for i in range(6)]
    ticks = [sum(r["runtime"][i] for r in runs) for i in range(3)]
    totals.add(
        phase,
        len(runs),
        len(runs) * 4096,
        *costs_shared,
        *ticks,
        max(r["runtime"][3] for r in runs),
    )


def tables(results):
    tune = Table(
        "phase method rate read completed selected median_ns free_ns Y_free_ratio early late shift mean"
    )
    summary = Table(
        "phase selection method rate read starts cell tapes return success escape timeout steps thrust hit regret"
    )
    contrasts = Table(
        "phase control starts cell tapes delta sd wins declines severe worst"
    )
    costs = Table(
        "phase method attempts completed updates current live_projections eval_calls core_ns mean_ns ema_ns fork_ns eval_ns failure_ns loss"
    )
    reads = Table(
        "phase selection vector_bytes median_ns free_ns Y_ratio free_ratio eval_calls eval_ns"
    )
    totals = Table(
        "phase tapes accepted collected live_rows collect_ns pack_ns price_ns init_ns wall_ns user_ns sys_ns child_rss_kib"
    )
    gates = Table(
        "phase status controls near ordinary protected gain cost_ratio free_ratio tolerance return_route cost_route"
    )
    for phase, (runs, selected, result) in results.items():
        tuning(tune, phase, runs, selected)
        methods(summary, contrasts, phase, runs, selected)
        accounting(costs, reads, totals, phase, runs, selected)
        gates.add(
            phase,
            *(
                result.get(k)
                for k in [
                    "status",
                    "controls",
                    "near",
                    "ordinary",
                    "protected",
                    "gain",
                    "cost_ratio",
                    "free_ratio",
                    "tolerance",
                    "return_route",
                    "cost_route",
                ]
            ),
        )
    return {
        "tuning": tune,
        "summary": summary,
        "paired": contrasts,
        "costs": costs,
        "deployment": reads,
        "resources": totals,
        "gates": gates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--all", action="store_true", help="verify every greedy decision"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="create absent tables")
    mode.add_argument(
        "--retrained",
        action="store_true",
        help="compare non-timing observations after fitting again",
    )
    opts = parser.parse_args()
    data = records.panels(opts.records, opts.all)
    fingerprints.check(opts, data)
    for key, tab in tables(data).items():
        if not opts.retrained or key in ("summary", "paired"):
            fingerprints.compare(key + ".tsv", tab.render(), opts.write)
        elif key == "tuning":

            def decisions(text):
                cols = [line.split("\t") for line in text.splitlines()]
                return [line[:6] + line[9:] for line in cols]

            require(
                decisions((fingerprints.HERE / "tuning.tsv").read_text())
                == decisions(tab.render()),
                "tuning mismatch",
            )
        elif key == "gates":
            print("new time measurements and decisions")
            print(tab.render(), end="")
    for phase, (runs, _, test) in data.items():
        actions = sum(r["checked"] for r in runs)
        supplied = sum(sum(v[0] for v in r["calls"].values()) for r in runs)
        print(
            phase,
            test["status"],
            "verified greedy calls",
            actions,
            "of",
            supplied,
            "replayed steps",
        )
        if test["status"] == "stop":
            print("stopped by protocol")
    if len(data) == 1:
        print("no validation panel opened")


if __name__ == "__main__":
    main()
