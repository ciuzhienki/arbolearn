"""Score both policies and both eight-candidate ceilings on identical histories."""

import statistics as st
import sys
from collections import Counter
from itertools import product

import design as d
import trajectory as t
from policies import coverage, policy
from records import BUDGETS, FIXED, require
from tables import LIMIT, table

N = sum(d.c.BLIND.values())


def gap(left, right):
    delta = left - right
    return 0.0 if abs(delta) <= d.c.TOL else delta


def evaluate(window, cases):
    cache = {}

    def evaluate_tag(arm, tag):
        pair = arm, tag
        if pair not in cache:
            name, threshold = tag.split("/")
            cache[pair] = policy(window.fits[arm], name, int(threshold))
        return cache[pair]

    shared = {}
    for j, arm in enumerate(d.ARMS):
        models = [evaluate_tag(j, f"{label}/1") for label in FIXED]
        high = max(v.mean for v in models)
        shared[arm + "_best"] = next(v for v in models if high - v.mean <= d.c.TOL)
        shared[arm + "_uniform"] = models[0]
        shared[arm + "_final"] = evaluate_tag(j, "read9/1")
    reports = {}
    for setting, options in cases.items():
        results = shared.copy()
        results["planner"] = evaluate_tag(d.ARMS.index("all"), options["planner"])
        results["prefix_matched"] = evaluate_tag(
            d.ARMS.index("prefix"), options["all_fixed"]
        )
        for j, arm in enumerate(d.ARMS):
            for kind in ("fixed", "grid"):
                key = f"{arm}_{kind}"
                results[key] = evaluate_tag(j, options[key])
            raw = options[arm + "_fixed"].split("/")[0] + "/0"
            results[arm + "_unmasked"] = evaluate_tag(j, raw)
        reports[setting] = results
    return reports


class Diagnostics:
    def __init__(self):
        self.values = Counter()
        self.losses = [[], []]

    def add(self, w):
        totals = self.values
        totals["fits"] += 1
        slots, absent, one, states, no_optimal = coverage(w.fits[0])
        totals.update(
            slots=slots,
            absent=absent,
            single=one,
            states=states,
            no_optimal=no_optimal,
            targets=w.backups,
            all_slots=w.full_slots,
            prefix_slots=w.prefix_slots,
            decisions=states * 9,
        )
        for i, name in enumerate(d.ARMS):
            totals[name + "_unseen"] += w.unsupported[i]
            self.losses[i].append((w.losses[i], w.last[i]))

    def finish(self):
        v = self.values
        require(
            v["fits"] == N and v["all_slots"] >= v["prefix_slots"] >= v["targets"] > 0,
            "incomplete menu diagnostics",
        )
        for i, name in enumerate(d.ARMS):
            values, last = zip(*self.losses[i], strict=True)
            v[name + "_huber"] = st.fmean(values)
            v[name + "_last"] = st.fmean(last)
        v["removed"] = 1 - v["prefix_slots"] / v["all_slots"]
        return dict(v)


def collect(records, bases, selected):
    require(
        list(d.BLIND.items())
        == [("a", 512), ("b", 512), ("late_a", 512), ("late_b", 512)]
        and d.ARMS == ("all", "prefix"),
        "unexpected panel or training order",
    )
    cells = {key: [] for key in product(d.SETTINGS, d.c.TASKS, BUDGETS)}
    diag = {
        key: Diagnostics() for key in product(("steady", "late"), d.c.TASKS, BUDGETS)
    }
    for panel, count in d.BLIND.items():
        late = panel.startswith("late_")
        logger = "late" if late else "steady"
        for pair in d.records(records, panel, bases):
            for task, row in zip(d.c.TASKS, pair, strict=True):
                for w in t.inspect(task, row):
                    diag[logger, task, w.end].add(w)
                    cell = f"{task}.{w.end}"
                    options = {"steady": selected["steady"][cell]}
                    if late:
                        options = {
                            "transfer": selected["steady"][cell],
                            "local": selected["late"][cell],
                        }
                    for setting, values in evaluate(w, options).items():
                        cells[setting, task, w.end].append(values)
        print(panel, count, "verified pairs per task", file=sys.stderr, flush=True)
    return cells, {k: v.finish() for k, v in diag.items()}


def reports(cells, diagnostics):
    matrix = []
    for key, group in cells.items():
        require(len(group) == N, "incomplete outcomes")
        fixed = [values["all_fixed"] for values in group]
        for name in group[0]:
            results = [values[name] for values in group]
            measures = [
                st.fmean(getattr(v, k) for v in results)
                if getattr(results[0], k) is not None
                else "na"
                for k in ("mean", "start", "regret", "hits", "concordance", "gap_mae")
            ]
            counts = [
                sum(getattr(v, k) for v in results)
                if getattr(results[0], k) is not None
                else "na"
                for k in ("masked", "unsupported", "single")
            ]
            differences = [
                gap(x.mean, y.mean) for x, y in zip(results, fixed, strict=True)
            ]
            reset = [gap(x.start, y.start) for x, y in zip(results, fixed, strict=True)]
            severe = sum(
                min(x, y) < -LIMIT[key[1]]
                for x, y in zip(differences, reset, strict=True)
            )
            matrix.append(
                (
                    *key,
                    name,
                    N,
                    *measures,
                    *counts,
                    st.fmean(differences),
                    sum(v > 0 for v in differences),
                    sum(v < 0 for v in differences),
                    min(differences),
                    sum(v < 0 for v in reset),
                    min(reset),
                    severe,
                )
            )
    names = list(next(iter(diagnostics.values())))
    return {
        "metrics.tsv": table(
            "setting task updates policy fits mean reset regret hits rank gap_error mask_changes "
            "unsupported singleton delta_all_fixed wins losses worst reset_losses reset_worst severe",
            matrix,
        ),
        "exposure.tsv": table(
            "logger task updates " + " ".join(names),
            [(*k, *(v[name] for name in names)) for k, v in diagnostics.items()],
        ),
    }
