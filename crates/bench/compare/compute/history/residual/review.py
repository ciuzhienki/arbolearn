"""Recompute fixed choices and the development stopping rule from the paired records."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import panel
import worker as w
from worker import MODES, digest, m, p, require

COMPARATORS = ("F", "A", "K", "R0", "G", "G1", "P", "KG", "KP", "optimal")
EPS = p.EPS


def severe(x):
    return x <= -0.025 + EPS


def difference(gains, ref, tasks, modes):
    variances = []
    means = []
    for task in tasks:
        matched = [
            gains[task, v, t, s, ref]
            for v, t, s in itertools.product(m.MASKS, m.BUDGETS, modes)
        ]
        seed = list(map(fmean, zip(*matched, strict=True)))
        require(len(seed) == w.PANELS["screen"], "incomplete comparison")
        means.append(fmean(seed))
        variances.append(stdev(seed) ** 2 / len(seed))
    return fmean(means), math.sqrt(sum(variances)) / len(tasks)


def decisions(gains, risks):
    table = [("task", "mode", "reference", "gain", "paired_se")]
    result = {}
    for tasks in (m.TASKS, *((t,) for t in m.TASKS)):
        label = "all" if len(tasks) > 1 else tasks[0]
        for modes in (MODES[:2], *((s,) for s in MODES)):
            for ref in COMPARATORS:
                point, se = difference(gains, ref, tasks, modes)
                key = label, "".join(modes), ref
                table.append((*key, point, se))
                result[key] = point
    gates = [("scope", "gain_or_count", "pass")]
    for ref in ("F", "A", "G", "G1"):
        point = result["all", "SJ", ref]
        gates.append((f"SJ_{ref}", point, point > (0.0005 if ref == "F" else 0.0)))
    for task in m.TASKS:
        point = result[task, "SJ", "F"]
        gates.append((task, point, point > 0.0))
    for s in ("J", "L"):
        point = result["all", s, "F"]
        gates.append((s, point, point > -0.001))
    count = sum(row[4] for row in risks[1:] if row[2] == "R")
    gates.append(("losses", count, count == 0))
    gates.append(
        ("advance", sum(k for _, _, k in gates[1:]), all(k for _, _, k in gates[1:]))
    )
    return {"overall.tsv": p.text(table), "decision.tsv": p.text(gates)}


def evaluate(data, measures, selected):
    matrix = [
        (
            "task",
            "visible",
            "updates",
            "mode",
            "reference",
            "R",
            "ref",
            "gain",
            "paired_se",
            "declines",
            "severe",
            "reverse_severe",
            "worst",
            "index",
        )
    ]
    weights = [
        (
            "task",
            "visible",
            "updates",
            "mode",
            "mean_weight",
            "mean_unsupported",
            "mean_changes",
        )
    ]
    risks = [("task", "mode", "method", "seeds", "severe_outcomes", "flagged_seeds")]
    gains = {}
    for task, v, t in m.KEYS:
        for s in MODES:
            key = task, v, t, s
            rows = data[key]
            require(
                len(rows) == len(measures[key]) == w.PANELS["screen"],
                "incomplete screening data",
            )
            weights.append((*key, *map(fmean, zip(*measures[key], strict=True))))
            for ref in COMPARATORS:
                name = ref
                if ref in panel.ORDINARY or ref in panel.INFORMED:
                    mode = s if ref in panel.INFORMED else "both"
                    name = selected[task, v, t, mode, ref]
                d = [r["R"] - r[name] for r in rows]
                gains[*key, ref] = d
                matrix.append(
                    (
                        *key,
                        ref,
                        fmean(r["R"] for r in rows),
                        fmean(r[name] for r in rows),
                        fmean(d),
                        stdev(d) / math.sqrt(len(d)),
                        sum(x < -EPS for x in d),
                        sum(map(severe, d)),
                        sum(severe(-x) for x in d),
                        min(d),
                        d.index(min(d)),
                    )
                )
    for task, s, method in itertools.product(m.TASKS, MODES, ("R", "A")):
        outcomes = [
            [severe(r[method] - r["F"]) for r in data[task, v, t, s]]
            for v, t in itertools.product(m.MASKS, m.BUDGETS)
        ]
        any_loss = sum(map(any, zip(*outcomes, strict=True)))
        risks.append(
            (task, s, method, w.PANELS["screen"], sum(map(sum, outcomes)), any_loss)
        )
    return {
        **decisions(gains, risks),
        "matrix.tsv": p.text(matrix),
        "risk.tsv": p.text(risks),
        "evidence.tsv": p.text(weights),
    }


def audit(folder):
    require(
        folder.is_dir() and {f.name for f in folder.iterdir()} == set(w.FILES),
        "missing or extra records",
    )
    require(
        all(x.is_file() and not x.is_symlink() for x in folder.iterdir()),
        "invalid records",
    )
    info = json.loads((folder / "workflow.json").read_text())
    require(
        info["source"] == w.check_source()
        and info["protocol"] == digest(w.HERE / "protocol.md"),
        "source",
    )
    payload = []
    fields = ("sample", "mask", "moments", "training", "average", "read", "correction")
    costs = [
        (
            "panel",
            "jobs",
            "fits",
            "transition_tickets",
            "generated_observations",
            "label_uses",
            "online",
            "target",
            "evaluation",
            *fields,
            "collect",
            "check",
        )
    ]
    for name, root in w.roots().items():
        meta = info[name]
        for field in ("source", "protocol", "selection"):
            require(meta[field] == info[field], "stage lock")
        require(
            digest(folder / f"{name}.gz") == meta["body"], "altered stage or timing"
        )
        rows, measures, spent, sha = panel.decode(folder / f"{name}.gz", name, root)
        require(meta["payload"] == sha, "payload")
        payload.append(f"{sha}  {name}\n")
        jobs = meta["jobs"]
        require(jobs == len(m.TASKS) * w.PANELS[name], "jobs")
        counts = [
            (v, len(ids))
            for _, _, _, schedule, _ in w.jobs(name, root, w.fixed())
            for (_, v), ids in schedule.items()
        ]
        fits = spent["fits"]
        require(fits == sum(n for _, n in counts), "fit total")
        labels = 672 * 30 * sum(v * n for v, n in counts)
        for key in (*fields, "fits"):
            require(
                meta["spent"][key] > 0
                and (key == "correction" or spent[key] == meta["spent"][key]),
                "timing",
            )
        costs.append(
            (
                name,
                jobs,
                fits,
                jobs * 90 * 672,
                jobs * 3 * 90 * 672,
                labels,
                fits * 30 * 672,
                fits * 20 * (1 + 672 // 28),
                fits * 30 * len(m.READOUTS) * len(m.BUDGETS),
                *(meta["spent"][k] / 1e9 for k in fields),
                meta["collect_s"],
                meta["check_s"],
            )
        )
        if name == "tune":
            choices, table = panel.tune(rows)
            lock = folder / "selected.tsv"
            require(
                lock.read_text() == table and digest(lock) == info["selection"],
                "changed controls",
            )
    return {
        "selected.tsv": table,
        "costs.tsv": p.text(costs),
        "payload.sha256": "".join(payload),
        **evaluate(rows, measures, choices),
    }


def review(folder, freeze=False, fresh=False):
    lock = w.HERE / "records.sha256"
    if not freeze and not fresh:
        require(lock.read_text() == w.manifest(folder, w.FILES), "different archive")
    out = audit(folder)
    if freeze:
        with lock.open("x") as f:
            f.write(w.manifest(folder, w.FILES))
    for name, text in out.items():
        dest = w.HERE / name
        if freeze:
            with dest.open("x") as f:
                f.write(text)
        if not fresh or name != "costs.tsv":
            require(text == dest.read_text(), "summary mismatch: " + name)
    print(out["decision.tsv"], end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fresh", action="store_true")
    group.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    review(args.records, args.freeze, args.fresh)
