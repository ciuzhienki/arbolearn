"""A paired developmental screen. Stop-specific filters never double the sample size."""

import statistics as st
from collections import defaultdict
from time import perf_counter_ns

from clocks import traffic
from design_triangle import ARMS, PAIRS, STOPS, TASKS, N, d, ranks, require
from evidence import scalar
from gates import LABELS, LIMIT, blocks, losses, se
from gates import delta as difference
from gates import summary as describe
from inspect_triangle import dates, inspect
from recheck import averages

Z = st.NormalDist().inv_cdf(1 - 0.05 / (2 * len(TASKS) * len(STOPS) * len(PAIRS)))


def clears(v, margin):
    return min(blocks(v)) > margin and st.fmean(v) > margin + se(v)


def contrasts(cells):
    rows = [(*LABELS[:1], "stop", *LABELS[2:], "worst_offset", "low", "high")]
    phase = [
        ("task", "stop", "left", "right", "boundary", "n", "mean", "severe", "worst")
    ]
    flags = [("task", "candidate", "margin", "means", "risk", "screen")]
    joint = [("task", "left", "right", "pairs", "severe_either", "severe_both")]
    for task in TASKS:
        deltas = {}
        for a, b in PAIRS:
            both = []
            for stop in STOPS:
                results = cells[task, stop]
                v = [difference(values[a], values[b]) for _, values in results]
                require(len(v) == N, "incomplete comparison")
                deltas[a, b, stop] = v
                summary = describe(v)
                key = (task, stop, a, b)
                width = Z * summary[2]
                rows.append(
                    (
                        *key,
                        *summary,
                        v.index(min(v)) + 1,
                        summary[1] - width,
                        summary[1] + width,
                    )
                )
                both.append({i for i, x in enumerate(v) if x <= -LIMIT})
                for boundary in (False, True):
                    subset = [
                        x
                        for x, (t, _) in zip(v, results, strict=True)
                        if (t % 14 == 0) == boundary
                    ]
                    if subset:
                        phase.append(
                            (
                                *key,
                                int(boundary),
                                len(subset),
                                st.fmean(subset),
                                losses(subset),
                                min(subset),
                            )
                        )
            joint.append(
                (task, a, b, N, len(both[0] | both[1]), len(both[0] & both[1]))
            )
        for name, margin in (
            ("Triangle", -0.0005),
            ("Triangle", 0.0005),
            ("Copy", -0.0005),
        ):
            refs = ("U", "Best") if name == "Triangle" else ("Triangle", "U", "Best")
            tests = [deltas[name, ref, stop] for ref in refs for stop in STOPS]
            means = all(clears(v, margin) for v in tests)
            risk = all(losses(v) <= 2 for v in tests)
            flags.append(
                (task, name, margin, int(means), int(risk), int(means and risk))
            )
    return {
        k: d.text(v)
        for k, v in (
            ("summary.tsv", flags),
            ("pairs.tsv", rows),
            ("phase.tsv", phase),
            ("joint.tsv", joint),
        )
    }


def precision(scores, deployed, table, q, visible):
    """Differences attributable solely to the arithmetic of the accumulator."""
    baseline, actual = scores[16], scores[-1]
    first, second = d.e.panel.policy(baseline), d.e.panel.policy(actual)
    changed = sum(a != b for a, b in zip(first, second, strict=True))
    value = deployed if not changed else d.metrics(table, q, second, actual, visible)[0]
    delta = difference(value, deployed)
    diff = [abs(a - b) for a, b in zip(baseline, actual, strict=True)]
    return (
        sum(x > 0 for x in diff),
        max(diff),
        changed,
        changed > 0,
        delta != 0,
        abs(delta),
    )


class Report:
    def __init__(self):
        self.choices = ranks()
        self.training = defaultdict(list)
        self.metrics = defaultdict(list)
        self.returns = defaultdict(list)
        self.precision = defaultdict(list)
        self.score_ns = 0

    def record(self, task, request, sample):
        data = sample["data"]
        for i, (xs, win, scores) in enumerate(inspect(task, request, **sample)):
            start = perf_counter_ns()
            key = (task, STOPS[i])
            visible = data["visible"]
            table = d.exact_table(task, xs)
            q = d.backward(table)[1]
            rows = [(d.e.panel.policy(s), s) for s in scores[:-1]]
            rows.extend((bytes(p), None) for p in data["plans"][i])
            values = {}
            for method, (actions, pred) in zip(ARMS, rows, strict=True):
                stats = d.metrics(table, q, actions, pred, visible)
                self.metrics[(*key, method)].append(stats)
                values[method] = stats[0]
            values.update(
                {name: values[ref] for name, ref in self.choices[key].items()}
            )
            t = win["end"]
            self.returns[key].append((t, values))
            self.training[key].append(
                (
                    t,
                    t % 14,
                    scalar(win["huber"]) / t,
                    win["outside"] / (20 * t),
                    win["copies"],
                )
            )
            self.precision[key].append(
                precision(scores, values["Triangle"], table, q, visible)
            )
            self.score_ns += perf_counter_ns() - start

    def economics(self):
        out = [
            (
                "task",
                "stop",
                "n",
                "steps",
                "samples",
                "backups",
                "copies",
                "distinct_exports",
                "full_reads_B",
                "full_writes_B",
                "copy_reads_B",
                "copy_writes_B",
            )
        ]
        for key, rows in self.training.items():
            steps = [r[0] for r in rows]
            full, read, write = traffic(steps, 1)
            copy, small_read, small_write = traffic(steps, 14)
            early, late = (self.training[key[0], name] for name in STOPS)
            exports = sum(
                sum(day <= t for day in set(dates(x[0])) | set(dates(y[0])))
                for x, y, t in zip(early, late, steps, strict=True)
            )
            out.append(
                (
                    *key,
                    len(rows),
                    full,
                    30 * full,
                    20 * full,
                    copy,
                    exports,
                    read,
                    write,
                    small_read,
                    small_write,
                )
            )
        return d.text(out)

    def finish(self):
        output = contrasts(self.returns)
        output["traffic.tsv"] = self.economics()
        output["fits.tsv"] = d.text(
            [
                (
                    "task",
                    "stop",
                    "n",
                    "updates",
                    "stale",
                    "mean_huber",
                    "unsupported",
                    "copies",
                    "point",
                    "best",
                ),
                *(
                    (
                        *k,
                        len(r),
                        *averages(r),
                        self.choices[k]["Point"],
                        self.choices[k]["Best"],
                    )
                    for k, r in self.training.items()
                ),
            ]
        )
        output["policies.tsv"] = d.text(
            [
                (
                    "task",
                    "stop",
                    "method",
                    "n",
                    "return",
                    "stage_zero",
                    "regret",
                    "hit",
                    "agreement",
                    "gap_error",
                    "unsupported",
                    "se",
                ),
                *(
                    (*k, len(v), *averages(v), se([r[0] for r in v]))
                    for k, v in self.metrics.items()
                ),
            ]
        )
        output["precision.tsv"] = d.text(
            [
                (
                    "task",
                    "stop",
                    "n",
                    "scores",
                    "largest",
                    "actions",
                    "policies",
                    "returns",
                    "worst",
                ),
                *(
                    (
                        *k,
                        len(v),
                        *(
                            op(col)
                            for op, col in zip(
                                (sum, max, sum, sum, sum, max),
                                zip(*v, strict=True),
                                strict=True,
                            )
                        ),
                    )
                    for k, v in self.precision.items()
                ),
            ]
        )
        return output
