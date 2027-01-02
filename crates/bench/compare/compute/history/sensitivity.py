# usage: sensitivity.py --records DIR [--export DIR]
"""Post hoc checks for threshold ties and the relation between training loss and policy return."""

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

import audit
import records as r
from oracle import EPS, score, table
from review import BLIND, text


def exact_window(changes, observed):
    """Compare the recorded floating point resets to exact integer comparisons."""
    length = 1
    cumulative = ties = extra = missed = 0
    for i, changed in enumerate(changes):
        if i:
            ties += i * changed == cumulative
            reset = i * changed > cumulative
            extra += observed[i + 1] == 1 and not reset
            missed += observed[i + 1] > 1 and reset
            if reset:
                length = 0
        length += 1
        cumulative += changed
    return length, ties, extra, missed


def window(fit):
    previous = None
    changes = []
    for name in r.SINGLES:
        q = fit.scores[name]
        orders = [q[s + a] >= q[s + b] for s in range(0, 90, 3) for a, b in audit.PAIRS]
        if previous is not None:
            changes.append(sum(a != b for a, b in zip(previous, orders, strict=True)))
        previous = orders
    return exact_window(changes, fit.probes[::3])


def inspect(folder):
    r.source()
    r.require(
        r.manifest(folder, r.FILES) == (r.HERE / "records.sha256").read_text(),
        "archive digest changed",
    )
    seeds = r.roots(r.HERE / "seeds.tsv")
    with (folder / "selected.tsv").open() as file:
        fixed = {
            (row["task"], int(row["updates"])): row["fixed"]
            for row in csv.DictReader(file, delimiter="\t")
        }
    groups = defaultdict(list)
    references = {}
    for panel in BLIND:
        for fit in r.read_panel(folder, panel, seeds[panel]):
            key = fit.job.task, fit.budget
            rows = table(fit.job.task, "inside")
            length, ties, extra, missed = window(fit)
            changed = length != fit.probes[-3]
            actions = 0
            delta = 0.0
            if fit.loss == "huber" and changed:
                model = audit.mix(fit.models, [0.0] * (9 - length) + [1.0] * length)
                integer = score(audit.project(model, 54), rows)
                baseline = score(fit.scores["stable"], rows)
                actions = sum(
                    i != j
                    for i, j in zip(integer.actions, baseline.actions, strict=True)
                )
                delta = integer.value - baseline.value
            value = score(fit.scores[fixed[key]], rows).value
            late = fit.metrics[-1]
            if fit.loss == "huber":
                references[fit.budget] = fit.job, late, value
            job, loss, original = references[fit.budget]
            r.require(job == fit.job, "unpaired history")
            lower = late < loss
            higher = late > loss
            groups[(*key, fit.loss)].append(
                (
                    ties,
                    extra,
                    missed,
                    changed,
                    actions,
                    delta,
                    lower,
                    lower and value < original - EPS,
                    higher,
                    higher and value > original + EPS,
                )
            )
    yield (
        "task",
        "updates",
        "loss",
        "fits",
        "threshold_ties",
        "extra_resets",
        "missed_resets",
        "different_windows",
        "changed_actions",
        "mean_change",
        "lower_loss",
        "lower_and_worse",
        "higher_loss",
        "higher_and_better",
    )
    for key in itertools.product(r.TASKS, r.BUDGETS, r.LOSSES):
        data = groups[key]
        r.require(len(data) == 128, "incomplete sensitivity group")
        totals = [sum(col) for col in zip(*data, strict=True)]
        if key[-1] != "huber":
            totals[4:6] = ["-", "-"]
        else:
            totals[5] = math.fsum(row[5] for row in data) / len(data)
        yield (*key, len(data), *totals)


def main():
    parser = argparse.ArgumentParser(
        usage="sensitivity.py --records DIR [--export DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    try:
        name = "sensitivity.tsv"
        output = text(inspect(args.records))
        if args.export:
            with (args.export / name).open("x") as file:
                file.write(output)
        else:
            r.require(
                (r.HERE / name).read_text() == output, "changed post hoc diagnostics"
            )
    except (ValueError, OSError, EOFError) as exc:
        parser.error(str(exc))
    print("Post hoc history diagnostics complete.")


if __name__ == "__main__":
    main()
