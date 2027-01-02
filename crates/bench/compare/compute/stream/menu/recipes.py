"""Use exact development scores and held-out validation on separate behavior panels."""

import hashlib
import statistics as st
from collections import defaultdict
from itertools import product

import design as d
import trajectory as t
from calibrate import finalists, options, score, shortlist
from records import BUDGETS, require
from tables import table

MODELS = tuple(v for v in options() if not v.startswith("plan/"))
PLANS = tuple(v for v in options() if v.startswith("plan/"))


def inventory():
    return [*(f"{m}:{k}" for m in d.ARMS for k in MODELS), *PLANS]


def groups(dev):
    result = {}
    require(set(dev) == set(inventory()), "incomplete development")
    for arm in d.ARMS:
        values = {k: dev[f"{arm}:{k}"] for k in MODELS}
        selected = finalists(values | {k: dev[k] for k in PLANS})
        for name in ("fixed", "grid"):
            result[f"{arm}_{name}"] = [f"{arm}:{tag}" for tag in selected[name]]
    result["planner"] = shortlist(PLANS, dev)
    return result


def measure(folder, name, bases, previous):
    require(
        name in d.CAL and ("development" in name) == (previous is None),
        "wrong calibration panel",
    )
    labels = {}
    for task, end in product(d.c.TASKS, BUDGETS):
        key = f"{task}.{end}"
        if previous is None:
            labels[key] = inventory()
        else:
            labels[key] = sorted(
                {tag for v in groups(previous[key]).values() for tag in v}
            )
    data = defaultdict(lambda: defaultdict(list))
    for items in d.records(folder, name, bases):
        for task, row in zip(d.c.TASKS, items, strict=True):
            for window in t.inspect(task, row):
                key = f"{task}.{window.end}"
                for label in labels[key]:
                    arm, _, tag = label.rpartition(":")
                    fit = window.fits[int(arm == "prefix")]
                    data[key][label].append(score(fit, tag))
    result = {}
    for key, values in data.items():
        require(
            all(len(v) == d.CAL[name] for v in values.values()),
            "missing calibration scores",
        )
        result[key] = {label: st.fmean(v) for label, v in values.items()}
    return result


def choose(source, dev, val):
    winners = {}
    rows = []
    names = ("all_fixed", "all_grid", "prefix_fixed", "prefix_grid", "planner")
    for task, end in product(d.c.TASKS, BUDGETS):
        key = f"{task}.{end}"
        labels = groups(dev[key])
        valid = val[key]
        require(
            set(valid) == {x for v in labels.values() for x in v}, "validation choice"
        )
        picks = {name: shortlist(labels[name], valid, 1)[0] for name in names}
        winners[key] = {k: v.rpartition(":")[-1] for k, v in picks.items()}
        scores = [(winners[key][k], valid[picks[k]]) for k in names]
        rows.append(
            (
                source,
                task,
                end,
                len(dev[key]),
                len(valid),
                *(v for pair in scores for v in pair),
            )
        )
    return winners, table(
        "calibration task updates dev_scores val_scores "
        + " ".join(f"{k} {k}_mean" for k in names),
        rows,
    )


def combine(parts):
    fixed = {name: v[0] for name, v in parts.items()}
    text = parts["steady"][1] + parts["late"][1].partition("\n")[2]
    return fixed, text


def lock(text):
    return hashlib.sha256(text.encode()).hexdigest()


def reproduce(folder, bases, panels):
    result = {}
    for tag, pair in [("steady", d.STEADY), ("late", d.LATE)]:
        dev = None
        for panel in pair:
            values = measure(folder, panel, bases, dev)
            require(values == panels[panel]["labels"], "mismatched calibration scores")
            if dev is None:
                dev = values
            else:
                result[tag] = choose(tag, dev, values)
    reference = lock(result["steady"][1])
    require(
        all(panels[k]["steady"] == reference for k in d.LATE), "missing transfer lock"
    )
    return combine(result)
