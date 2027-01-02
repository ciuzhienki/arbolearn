"""Tabulate the planned contrasts and descriptive diagnostics."""

import csv
import io
import statistics as st
from itertools import product
from operator import attrgetter

from audit import Outcome, checkpoint_bytes
from intervals import TESTS, bootstrap, clusters, counts, inference
from records import (
    ADAPTIVE,
    BUDGETS,
    FIXED,
    HISTORICAL,
    LOSSES,
    PANELS,
    RULES,
    TABLES,
    TASKS,
    checkpoints,
    dates,
    require,
    scope,
)

LIMIT = {"cliff": 1, "lake": 0.05, "inventory": 1}


def table(header, rows):
    names = header.split()
    dst = io.StringIO()
    out = csv.writer(dst, delimiter="\t", lineterminator="\n")
    out.writerow(names)
    for row in rows:
        require(len(row) == len(names), "wrong number of columns")
        out.writerow(f"{x:.10g}" if isinstance(x, float) else x for x in row)
    return dst.getvalue()


def difference(outcomes, name, reference):
    return [row.outcomes[name].mean - row.outcomes[reference].mean for row in outcomes]


def primary(groups, winners):
    differences, controls = {}, {}
    for task, end in product(TASKS, BUDGETS):
        key = scope(task, "huber", end)
        fixed = winners[key]
        history = str(HISTORICAL[task] * end // 1536)
        contrasts = [
            ("uniform", "historical", history),
            ("uniform", "checkpoint", fixed["checkpoint"]),
        ]
        for name in ADAPTIVE:
            contrasts.extend(
                (
                    (name, "fixed", fixed["fixed"]),
                    (name, "development", f"fixed_{name}"),
                    (name, "partner", f"exchange_{name}"),
                )
            )
        for name, control, reference in contrasts:
            contrast = (task, end, name, control)
            controls[contrast] = reference
            differences[contrast] = difference(groups[key], name, reference)
    require(len(differences) == TESTS, "wrong family size")
    return differences, controls


def summary(groups, winners):
    delta, controls = primary(groups, winners)
    distribution = bootstrap({k: clusters(d) for k, d in delta.items()})
    rows = []
    for k, differences in delta.items():
        task, end, name, _ = k
        outcomes = groups[scope(task, "huber", end)]
        ref = controls[k]
        worst = differences.index(min(differences))
        panel = "a" if worst < PANELS["a"] else "b"
        rows.append(
            (
                *k,
                ref,
                len(differences),
                len(differences) // 2,
                st.fmean(r.outcomes[name].mean for r in outcomes),
                st.fmean(r.outcomes[ref].mean for r in outcomes),
                *inference(differences, LIMIT[task], distribution[k]),
                panel,
                1 + worst % PANELS["a"],
            )
        )
    return table(
        "task end method control reference seeds clusters mean baseline "
        "delta_a delta_b delta se lower upper boot_low boot_high wins ties losses worst "
        "severe clusters_severe upper_risk positive passes worst_panel worst_offset",
        rows,
    )


def costs(run, name):
    p, end = run.parameters, run.end
    forwards, steps, probes, extra = 1, end, 0, 0
    if name == "nine":
        forwards, extra = 9, 8 * 4 * p
    elif name == "direct":
        extra = 8 * p
    elif name.isdecimal():
        steps = int(name)
        if steps != end:
            extra = 4 * p
    elif name in TABLES:
        extra = 8 * (p + 9)
    else:
        require(name in RULES, "unknown method")
        extra = checkpoint_bytes(run.task, name)
        if name not in FIXED:
            probes = 9
    return steps, steps * TASKS[run.task], probes, forwards, forwards * p * 4, extra


def cell(task, loss, end, groups, winners):
    key = scope(task, loss, end)
    runs = groups[key]
    fixed = winners[key]["fixed"]
    other = groups[scope(task, "huber", end)]
    methods = (*map(str, sorted(checkpoints(end))), *RULES, *TABLES, "direct", "nine")
    for name in methods:
        points = [r.outcomes[name] for r in runs]
        means = [
            st.fmean(map(attrgetter(field), points)) for field in Outcome._fields[:-1]
        ]
        changed = sum(
            action != ref
            for r in runs
            for action, ref in zip(
                r.outcomes[name].actions, r.outcomes["nine"].actions, strict=True
            )
        )
        differences = difference(runs, name, fixed)
        yield (
            task,
            loss,
            end,
            name,
            len(runs),
            *means,
            st.fmean(r.tail for r in runs),
            changed,
            len(runs) * len(points[0].actions),
            *costs(runs[0], name),
            means[0] - st.fmean(r.outcomes[name].mean for r in other),
            fixed,
            st.fmean(differences),
            *counts(differences),
        )


def matrix(groups, winners):
    rows = (
        row
        for task, loss, end in product(TASKS, LOSSES, BUDGETS)
        for row in cell(task, loss, end, groups, winners)
    )
    return table(
        "task loss end method seeds mean start regret concordance optimal gap_mae huber_tail "
        "actions_vs_nine states earliest_stop standalone_rows probes forwards inference_bytes "
        "training_bytes vs_huber fixed delta wins ties losses worst",
        rows,
    )


def schedules(groups):
    rows = []
    for task, loss, end in product(TASKS, LOSSES, BUDGETS):
        runs = groups[scope(task, loss, end)]
        for method in ADAPTIVE:
            weights = [r.weights[method] for r in runs]
            peer = [r.weights[f"exchange_{method}"] for r in runs]
            require(
                weights[::2] == peer[1::2] and weights[1::2] == peer[::2],
                "unpaired schedule",
            )
            columns = list(zip(*weights, strict=True))
            variation = sum(st.variance(values) for values in columns)
            effective = st.fmean(1 / sum(x * x for x in w) for w in weights)
            rows.append(
                (
                    task,
                    loss,
                    end,
                    method,
                    ",".join(map(str, (t % 28 for t in dates(end)))),
                    sum(own != other for own, other in zip(weights, peer, strict=True))
                    // 2,
                    variation,
                    effective,
                    *map(st.fmean, columns),
                )
            )
    return table(
        "task loss end method target_ages distinct_pairs sum_variances effective_reads "
        "weight1 weight2 weight3 weight4 weight5 weight6 weight7 weight8 weight9",
        rows,
    )


def numerical(groups):
    rows = []
    for task, loss, end in product(TASKS, LOSSES, BUDGETS):
        runs = groups[scope(task, loss, end)]
        policies = sum(
            r.outcomes["direct"].actions != r.outcomes["uniform"].actions for r in runs
        )
        rows.append(
            (
                task,
                loss,
                end,
                len(runs),
                sum(r.ties for r in runs),
                sum(r.extra_resets for r in runs),
                sum(r.affected for r in runs),
                sum(r.changes for r in runs),
                sum(r.parameters for r in runs),
                max(r.q_error for r in runs),
                policies,
                *counts(difference(runs, "uniform", "direct")),
            )
        )
    return table(
        "task loss end seeds exact_ties extra_resets different_windows changed_parameters "
        "parameters max_q_error different_policies wins ties losses worst",
        rows,
    )
