"""Check paired validation and summarize cases where the choice matters."""

import argparse
import csv
import math
import statistics
from pathlib import Path

OLDER = ["open", "near", "middle", "far", "cliff"]
BASIC = tuple(f"{kind}-{layout}" for kind in ("dry", "slippery") for layout in OLDER)
SHIFTED = (
    *(f"slippery-{name}" for name in OLDER),
    *(f"upper-cliff-{r}" for r in range(2)),
    *(f"stock-{width}-{r}" for width in (4, 8) for r in range(width)),
    *(f"corridor-{name}-{r}" for name in OLDER[:-1] for r in range(2)),
)
RULES = {
    "selected_policy": "selected_delta",
    "lower": "lower_delta",
    "split": "split_delta",
}
LABELS = {"method", "task", "proposal", *RULES}
ARMS = ("control", "adjusted", "fixed")
TOL = 1e-11


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def equal(a, b):
    return a == b or math.isclose(float(a), float(b), abs_tol=TOL, rel_tol=TOL)


def close_fields(a, b, fields):
    for name in fields:
        valid = a[name] == b[name] if name in LABELS else equal(a[name], b[name])
        require(valid, (a["task"], a["collection_seed"], name, a[name], b[name]))


def winner(row, field, *, subtract_se=False):
    scores = {"uniform": 0.0}
    for label in ("source", "observed"):
        if label == "observed" and not int(row["starts"]):
            continue
        scores[label] = float(row[label + "_" + field])
        if subtract_se:
            scores[label] -= float(row[label + "_se"])
    return max(scores, key=scores.get)


def load(path, first, end, arms):
    data = {}
    with path.open(newline="") as handle:
        for r in csv.DictReader(handle):
            seed = int(r["collection_seed"])
            key = (seed, r["task"], r["method"])
            require(key not in data and r["method"] in arms, key)
            for name in r.keys() - LABELS:
                require(math.isfinite(float(r[name])), (key, name))
            for field in (
                "starts",
                "missing",
                "outcomes",
                "training_steps",
                "unsupported",
            ):
                require(int(r[field]) >= 0, (key, field))
            for method in ("observed", "source"):
                halves = float(r[method + "_first"]) + float(r[method + "_second"])
                require(equal(halves / 2, r[method + "_mean"]), key)
                require(float(r[method + "_se"]) >= 0, key)
            nominee = winner(r, "first")
            confirmed = nominee != "uniform" and float(r[nominee + "_second"]) > 0
            require(r["proposal"] == nominee, key)
            require(r["split"] == (nominee if confirmed else "uniform"), key)
            require(r["selected_policy"] == winner(r, "mean"), key)
            require(r["lower"] == winner(r, "mean", subtract_se=True), key)
            for policy, delta in RULES.items():
                selected = r[policy]
                require(selected in {"uniform", "observed", "source"}, key)
                gain = 0 if selected == "uniform" else r[selected + "_delta"]
                require(equal(r[delta], gain), (key, delta))
            data[key] = r
    for index in range(first, end):
        tasks = (
            BASIC if index < 61 else SHIFTED if index < 69 else (*SHIFTED, *BASIC[:5])
        )
        for task in tasks:
            rows = [data.pop((index * 100_000, task, arm)) for arm in arms]
            for candidate in rows[1:]:
                close_fields(
                    rows[0],
                    candidate,
                    (
                        "source_delta",
                        "observed_delta",
                        "uniform",
                        "training_steps",
                        "outcomes",
                        "missing",
                        "unsupported",
                        "starts",
                    ),
                )
                if int(candidate["missing"]):
                    close_fields(rows[0], candidate, candidate.keys() - {"method"})
            yield (index, task), rows
    require(not data, "additional cases")


def read(uniform, fixed):
    groups = dict(load(uniform, 29, 77, ARMS[:2]))
    published = Path("docs/performance/generalization/transfer-estimate-model.csv")
    with published.open(newline="") as handle:
        archive = list(csv.DictReader(handle))
    require(len(archive) == 80, "missing historical controls")
    for row in archive:
        case = (int(row["collection_seed"]) // 100_000, row["task"])
        close_fields(groups[case][0], row, row.keys())
    for key, rows in load(fixed, 69, 85, ARMS):
        if key[0] < 77:
            for before, after in zip(groups[key], rows[:2], strict=True):
                close_fields(before, after, before.keys())
        groups[key] = rows
        if key[1].startswith("dry-"):
            row = rows[2]
            require(int(row["missing"]) == int(row["unsupported"]) == 0, key)
            for prefix in ("observed", "source"):
                exact = float(row[prefix + "_delta"])
                diff = abs(float(row[prefix + "_mean"]) - exact)
                se = float(row[prefix + "_se"])
                require(
                    max(diff, se) < 1e-10 * (1 + abs(exact)), (key, prefix, diff, se)
                )
    require(len(groups) == 1048, "missing pairs")
    return groups


def classify(row):
    if int(row["missing"]) or int(row["unsupported"]):
        return "unsupported"
    if not int(row["starts"]):
        return "empty"
    return "supported" if float(row["observed_se"]) else "zero"


def sign(x):
    return int(x > TOL) - int(x < -TOL)


def gains(pairs, column):
    return [float(row["selected_delta"]) for row in (pair[column] for pair in pairs)]


def errors(rows):
    truth = [float(r["observed_delta"]) for r in rows]
    means = [float(r["observed_mean"]) for r in rows]
    mae = statistics.fmean(abs(x - y) for x, y in zip(means, truth, strict=True))
    false = sum(x > 0 and y < -TOL for x, y in zip(means, truth, strict=True))
    missed = sum(x <= 0 and y > TOL for x, y in zip(means, truth, strict=True))
    return mae, false, missed


def describe(cases, phase, kind, arm):
    supported = [group for group in cases if classify(group[0]) == "supported"]
    ratios = [
        float(g[arm]["observed_se"]) / float(g[0]["observed_se"]) for g in supported
    ]
    tasks = sorted({g[0]["task"] for g in supported})
    mae_ratios = []
    for task in tasks:
        group = [g for g in supported if g[0]["task"] == task]
        base, value = (errors([g[i] for g in group])[0] for i in (0, arm))
        if base:
            mae_ratios.append(value / base)
    row = {
        "blocks": phase,
        "dynamics": kind,
        "arm": ARMS[arm],
        "pairs": len(cases),
        "eligible": len(supported),
    }
    for status in ("unsupported", "empty", "zero"):
        row[status] = sum(classify(g[0]) == status for g in cases)
    row["median_se_ratio"] = statistics.median(ratios)
    row["smaller_se"] = sum(x < 1 - TOL for x in ratios)
    row["larger_se"] = sum(x > 1 + TOL for x in ratios)
    row["median_task_mae_ratio"] = statistics.median(mae_ratios)
    row["mae_tasks"] = len(mae_ratios)
    row["zero_error_tasks"] = len(tasks) - len(mae_ratios)
    for col, name in [(0, "raw"), (arm, "adjusted")]:
        _, row[name + "_false_positive"], row[name + "_missed_positive"] = errors(
            [g[col] for g in supported]
        )
        values = gains(cases, col)
        row[name + "_gains"] = sum(sign(v) > 0 for v in values)
        row[name + "_losses"] = sum(sign(v) < 0 for v in values)
    transitions = list(zip(gains(cases, 0), gains(cases, arm), strict=True))
    row["new_or_worse_loss"] = sum(y < min(0, x) - TOL for x, y in transitions)
    row["lost_gain"] = sum(y <= TOL < x for x, y in transitions)
    row["avoided_loss"] = sum(x < -TOL <= y for x, y in transitions)
    same = [g for g in cases if len({r["selected_policy"] for r in g}) == 1]
    row["same_winner"] = len(same)
    row["common_loss"] = sum(float(g[0]["selected_delta"]) < -TOL for g in same)
    return row


def summary(groups):
    for first, end in [(29, 61), (61, 69), (69, 77), (77, 85)]:
        for kind in ("dry", "stochastic"):
            cases = [
                group
                for (index, task), group in groups.items()
                if first <= index < end and (kind == "dry") == task.startswith("dry-")
            ]
            if cases:
                for arm in range(1, len(cases[0])):
                    yield describe(cases, f"{first}..{end - 1}", kind, arm)


def exceptions(groups):
    for _, group in sorted(groups.items()):
        first = group[0]
        changed = any(row[key] != first[key] for row in group[1:] for key in RULES)
        losses = any(
            float(row[k]) < -TOL
            for row in group
            for k in (*RULES.values(), "observed_delta")
        )
        if changed or losses:
            row = {
                name: first[name]
                for name in (
                    "task",
                    "collection_seed",
                    "source_delta",
                    "observed_delta",
                )
            }
            for i, arm in enumerate(ARMS):
                for field in (
                    *RULES,
                    "observed_mean",
                    "observed_se",
                    "source_mean",
                    "source_se",
                ):
                    row[arm + "_" + field] = group[i][field] if i < len(group) else "NA"
            yield row


def write(path, records):
    table = list(records)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uniform", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = read(args.uniform, args.fixed)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "summary.csv", summary(groups))
    write(args.output / "exceptions.csv", exceptions(groups))


if __name__ == "__main__":
    main()
