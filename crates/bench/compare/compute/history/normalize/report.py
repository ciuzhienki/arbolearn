"""Policy returns and paired contrasts use one observation per history at each stop."""

import statistics as st
from collections import defaultdict

from normalize_design import ALL, ARMS, PAIRS, STOPS, TASKS, N, d, require

# isort: split
from gates import LABELS, blocks, delta, losses, se, summary
from inspect_fit import counts, dates, inspect
from stats import SCALE, resampled

FAMILY = len(PAIRS) * len(STOPS) * len(TASKS)
Z = st.NormalDist().inv_cdf(1 - 0.025 / FAMILY)
DRAWS = 65536
MARGIN = 0.0005


def changes(returns, pair):
    def score(row, left):
        if "-" in left:
            a, b = left.split("-")
            return row[a] - row[b]
        return row[left]

    a, b = pair
    return [delta(score(row, a), score(row, b)) for row in returns]


def direction(v):
    if min(blocks(v)) > 0 and st.fmean(v) > se(v):
        return "positive"
    if max(blocks(v)) < 0 and st.fmean(v) < -se(v):
        return "negative"
    return "unclear"


def passes(v, margin):
    return min(blocks(v)) > margin and st.fmean(v) > margin + se(v)


def paired(cells):
    head = ("task", "stop", "left", "right")
    pairs = [
        (
            *head,
            *LABELS[4:],
            "worst_offset",
            "normal_low",
            "normal_high",
            "bootstrap_low",
            "bootstrap_high",
            "direction",
            "useful_gain",
        )
    ]
    joint = [("task", "left", "right", "either_severe", "both_severe")]
    flags = [(*head, "margin", "mean_pass", "tail_pass", "cell_pass")]
    overall = [("task", "cells", "mean_passes", "tail_passes", "passed", "advance")]
    for j, task in enumerate(TASKS):
        keys = [(stop, pair) for stop in STOPS for pair in PAIRS]
        values = [changes(cells[task, stop], pair) for stop, pair in keys]
        require(all(len(v) == N for v in values), "incomplete screen")
        boot = resampled(values, DRAWS, 98219 + j)
        tail = int(DRAWS * 0.025 / FAMILY)
        require(tail == 37, "changed family")
        severe = defaultdict(list)
        decisions = []
        for (stop, (a, b)), v, draws in zip(keys, values, boot, strict=True):
            row = summary(v)
            m, width = row[1], Z * row[2]
            draws.sort()
            low, high = draws[tail] / (SCALE * N), draws[-tail - 1] / (SCALE * N)
            status = (
                "excluded"
                if max(high, m + width) < MARGIN
                else ("favored" if min(low, m - width) > MARGIN else "unresolved")
            )
            if a == "N1-M1":
                row = (*row[:8], "-", "-", *row[10:])
                status = "-"
            pairs.append(
                (
                    task,
                    stop,
                    a,
                    b,
                    *row,
                    v.index(min(v)) + 1,
                    m - width,
                    m + width,
                    low,
                    high,
                    direction(v),
                    status,
                )
            )
            if a == "N1" and b != "U":
                margin = 0.0 if b == "M1" else -MARGIN
                mean_pass, tail_pass = passes(v, margin), losses(v) == 0
                decisions.append(
                    (int(mean_pass), int(tail_pass), int(mean_pass and tail_pass))
                )
                flags.append((task, stop, a, b, margin, *decisions[-1]))
            if a != "N1-M1":
                severe[a, b].append({i for i, x in enumerate(v) if x <= -0.025})
        for (a, b), (early, late) in severe.items():
            joint.append((task, a, b, len(early | late), len(early & late)))
        require(len(decisions) == 12, "default filters")
        tallies = tuple(map(sum, zip(*decisions, strict=True)))
        overall.append(
            (task, len(decisions), *tallies, int(tallies[-1] == len(decisions)))
        )
    require(len(overall) == 3, "missing task")
    totals = tuple(sum(col) for col in zip(*(r[1:5] for r in overall[1:]), strict=True))
    overall.append(("both", *totals, int(totals[0] == totals[-1])))
    return {
        name + ".tsv": d.text(data)
        for name, data in (
            ("pairs", pairs),
            ("joint", joint),
            ("filters", flags),
            ("summary", overall),
        )
    }


def costs(rows):
    out = [
        (
            "task",
            "stop",
            "arm",
            "n",
            "sample_us",
            "init_us",
            "setup_us",
            "prepare_us",
            "train_us",
            "resume_us",
            "checkpoint_bytes",
            "snapshot_us",
            "inference_us",
            "all_exports_us",
            "u_setup_us",
            "u_snapshot_us",
            "u_inference_us",
            "train_total_ms",
            "extra_audit_ms",
        )
    ]
    for (task, stop, name), measurements in rows.items():
        require(len(measurements) == N, "costs")

        def med(k, measurements=measurements):
            return st.median(v[k] for v in measurements) / 1000

        out.append(
            (
                task,
                stop,
                name,
                N,
                *(
                    med(k)
                    for k in (
                        "sampling",
                        "initialization",
                        "setup",
                        "prepare",
                        "train",
                        "restart",
                    )
                ),
                st.median(v["bytes"] for v in measurements),
                *(
                    med(k)
                    for k in (
                        "snapshot",
                        "infer",
                        "average",
                        "u_setup",
                        "u_snapshot",
                        "u_infer",
                    )
                ),
                sum(v["train"] for v in measurements) / 1e6,
                sum(v["audit"] for v in measurements) / 1e6 if stop == "late" else 0,
            )
        )
    return d.text(out)


def traffic(stops):
    header = (
        "task",
        "stop",
        "arm",
        "fits",
        "parameters",
        "deployment_bytes",
        "updates",
        "transactions",
        "optimizer_rows",
        "successor_rows",
        "extra_selector_rows",
        "forward_rows",
        "copies",
        "average_exports",
        "inference_batches",
        "u_batches",
        "audit_updates",
        "audit_forward_rows",
    )
    rows = [header]
    for task in TASKS:
        for h, stop in enumerate(STOPS):
            for index, name in enumerate(ARMS):
                n = 291 if index in (1, 3, 5) else 227
                steps = stops[task]
                updates = sum(t[h] for t in steps)
                counts_i = [counts(ends, ends[h], index) for ends in steps]
                transactions, syncs, selectors = map(sum, zip(*counts_i, strict=True))
                exports = transactions if name == "MD" else 0
                audited = steps[0][h]
                rows.append(
                    (
                        task,
                        stop,
                        name,
                        len(steps),
                        n,
                        n * 4,
                        updates,
                        transactions,
                        30 * updates,
                        20 * updates,
                        20 * selectors,
                        50 * updates + 20 * selectors,
                        syncs,
                        exports,
                        len(steps),
                        len(steps) if name == "MD" else 0,
                        audited,
                        50 * audited + 20 * counts_i[0][2],
                    )
                )
                if index == 0:
                    require(
                        all(
                            counts(ends, ends[h], index)[0]
                            == len({x for t in ends for x in dates(t) if x <= ends[h]})
                            for ends in steps
                        ),
                        "date count",
                    )
    return d.text(rows)


class Report:
    def __init__(self):
        self.stops = defaultdict(list)
        self.entries = defaultdict(list)
        self.returns = defaultdict(list)
        self.timers = defaultdict(list)

    def record(self, task, req, raw, cost, self_test=False):
        require(req["witness"] == (not self.stops[task]), "witness position")
        self.stops[task].append(req["ends"])
        xs = d.e.Job(task, 0, False, req["seeds"]).support
        table = d.exact_table(task, xs)
        q = d.backward(table)[1]
        policies = [{}, {}]
        for h, name, (pred, err, reversed_actions), loss, ns in inspect(
            task, req, raw, cost, self_test
        ):
            actions = d.e.panel.policy(pred)
            values = d.metrics(table, q, actions, pred, raw["visible"])
            key = (task, STOPS[h], name)
            self.entries[key].append((*values, err, reversed_actions, loss))
            policies[h][name] = values[0]
            if name != "U":
                stamp = next(a for a in cost["arms"] if ARMS[a["id"]] == name)
                self.timers[key].append(
                    {
                        **ns,
                        "audit": stamp["audit"],
                        "sampling": cost["sampling"] if h == 0 and name == "M1" else 0,
                        "initialization": cost["initialization"]
                        if h == 0 and name == "M1"
                        else 0,
                    }
                )
        for stop, row in zip(STOPS, policies, strict=True):
            require(set(row) == set(ALL), "missing policy")
            self.returns[task, stop].append(row)

    def tables(self):
        profile = [
            (
                "task",
                "stop",
                "arm",
                "n",
                "mean",
                "se",
                "low",
                "high",
                "worst",
                "stage_zero",
                "regret",
                "hit",
                "order",
                "gap_error",
                "outside",
                "max_score_error",
                "different_actions",
                "mean_huber",
            )
        ]
        for (task, stop, name), rows in self.entries.items():
            require(len(rows) == N, "policies")
            returns, *metrics, errors, disagreements, losses_ = zip(*rows, strict=True)
            m = st.fmean(returns)
            width = st.NormalDist().inv_cdf(0.975) * se(returns)
            profile.append(
                (
                    task,
                    stop,
                    name,
                    N,
                    m,
                    se(returns),
                    m - width,
                    m + width,
                    min(returns),
                    *map(st.fmean, metrics),
                    max(errors),
                    sum(disagreements),
                    "-" if name == "U" else st.fmean(losses_),
                )
            )
        return paired(self.returns) | {
            "policies.tsv": d.text(profile),
            "costs.tsv": costs(self.timers),
            "traffic.tsv": traffic(self.stops),
        }
