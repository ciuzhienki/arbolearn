"""Localize the largest blind losses by changing one decision at a time."""

import csv
import statistics as st
from collections import defaultdict
from itertools import product

import audit
import tables
from intervals import counts
from records import BUDGETS, HERE, TASKS, require, scope


def decisions(menus, frame):
    scores = audit.decode(frame["q"], menus)
    policy = bytes(
        menu[row.index(max(row))] for menu, row in zip(menus, scores, strict=True)
    )
    return policy, scores


def replace_one(task, actual, baseline):
    """Consider every differing state. Among ties prefer the earlier state."""
    choices = {}
    for i, (action, target) in enumerate(zip(actual, baseline, strict=True)):
        if action != target:
            policy = actual[:i] + bytes([target]) + actual[i + 1 :]
            choices[i] = audit.returns(task, policy)[0]
    require(choices, "no policy change")
    index = max(choices, key=choices.get)
    return index, choices[index], len(choices)


def localize(pair, item):
    task = item["task"]
    end = int(item["end"])
    side = (int(item["worst_offset"]) - 1) % 2
    _, live, truth = audit.oracle(task)
    menus = [pair["inputs"][side]["legal"][s] for s in live]
    window = pair["trials"]["huber"][side][BUDGETS.index(end)]
    rows = {str(p["step"]): p for p in window["checkpoints"]}
    rows.update(window["averages"])
    frame = rows[item["method"]]
    actual, q = decisions(menus, frame)
    baseline, _ = decisions(menus, rows[item["reference"]])
    before, start = audit.returns(task, actual)
    reference, ref_start = audit.returns(task, baseline)
    require(f"{before - reference:.10g}" == item["worst"], "different worst loss")
    idx, after, changed = replace_one(task, actual, baseline)
    state = live[idx]
    action, target = actual[idx], baseline[idx]
    gap = q[idx][menus[idx].index(action)] - q[idx][menus[idx].index(target)]
    value = truth[state][target] - truth[state][action]
    retained = int(frame["trace"][-1][1]) if item["method"] == "stable" else "na"
    return (
        task,
        end,
        item["method"],
        item["control"],
        item["reference"],
        item["worst_panel"],
        item["worst_offset"],
        before - reference,
        start - ref_start,
        retained,
        changed,
        state,
        action,
        target,
        gap,
        value,
        after - before,
        after - reference,
    )


def resets(groups, winners):
    rows = []
    for task, end in product(TASKS, BUDGETS):
        key = scope(task, "huber", end)
        ref = winners[key]["fixed"]
        for suffix in ("last", "multiple"):
            runs = [
                run for run in groups[key] if (run.retained == 1) == (suffix == "last")
            ]
            if not runs:
                continue
            delta = tables.difference(runs, "stable", ref)
            exchange = tables.difference(runs, "stable", "exchange_stable")
            rows.append(
                (
                    task,
                    end,
                    ref,
                    suffix,
                    len(runs),
                    st.fmean(delta),
                    *counts(delta),
                    sum(d < -tables.LIMIT[task] for d in delta),
                    st.fmean(exchange),
                )
            )
    return tables.table(
        "task end reference suffix seeds delta wins ties losses worst severe vs_exchange",
        rows,
    )


def starts(groups, controls):
    """Contrast the reset start and uniform live starts under the original primary policies."""
    rows = []
    for key, ref in controls.items():
        task, end, method, control = key
        runs = groups[scope(task, "huber", end)]
        pairs = [(r.outcomes[method], r.outcomes[ref]) for r in runs]
        delta = [a.start - b.start for a, b in pairs]
        limit = tables.LIMIT[task]
        hidden = sum(
            a.start - b.start < -limit and a.mean - b.mean >= -limit for a, b in pairs
        )
        cliff = ["na"] * 6
        if task == "cliff":
            _, live, truth = audit.oracle(task)
            optimum = st.fmean(max(truth[s]) for s in live)
            gaps = [optimum - b.mean for _, b in pairs]
            cliff = [
                sum(not a.goal for a, _ in pairs),
                sum(not b.goal for _, b in pairs),
                sum(b.goal and not a.goal for a, b in pairs),
                st.fmean(gaps),
                sum(x > 1e-10 for x in gaps),
                sum(
                    max(x, y) > 1e-10
                    for x, y in zip(gaps[::2], gaps[1::2], strict=True)
                ),
            ]
        per_panel = 96 * TASKS[task] * end
        rows.append(
            (
                *key,
                ref,
                len(runs),
                st.fmean(delta),
                *counts(delta),
                sum(x < -limit for x in delta),
                hidden,
                *cliff,
                per_panel if control in ("fixed", "checkpoint", "development") else 0,
                per_panel if control in ("fixed", "checkpoint") else 0,
            )
        )
    return tables.table(
        "task end method control reference seeds start_delta wins ties losses worst "
        "start_severe missed_by_live_mean missed_goal reference_missed_goal lost_goal "
        "reference_headroom reference_suboptimal reference_suboptimal_pairs "
        "reference_development_rows reference_validation_rows",
        rows,
    )


class Cases:
    def __init__(self):
        self.by_pair = defaultdict(list)
        self.rows = []
        with (HERE / "summary.tsv").open() as source:
            for row in csv.DictReader(source, delimiter="\t"):
                if int(row["losses"]) > 0:
                    first = 1 + 2 * ((int(row["worst_offset"]) - 1) // 2)
                    self.by_pair[row["worst_panel"], first].append(row)

    def observe(self, group, panel, offset):
        for item in self.by_pair.pop((panel, offset), ()):
            self.rows.append(localize(group[item["task"]], item))

    def report(self):
        require(not self.by_pair, "unmatched failure cases")
        return tables.table(
            "task end method control reference panel offset loss start_change "
            "retained changed_actions state action replacement predicted_margin "
            "optimal_q_improvement gain_after_swap remaining_delta",
            sorted(self.rows),
        )
