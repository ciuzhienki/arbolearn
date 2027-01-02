"""Summarize matched outcomes at the physical-input level."""

import math
import statistics as st
from collections import Counter
from fractions import Fraction
from itertools import product

from audit import SETTINGS, TASKS, WIDTH, require


def anchors():
    table = {}
    for text in (WIDTH / "promises/selection.tsv").read_text().splitlines()[1:]:
        task, b, method, special, _ = text.split()
        require(special == {"L": "B4", "F": "AB"}[task], "special")
        table[task, int(b)] = method
    for text in (WIDTH / "backups/selected.tsv").read_text().splitlines()[1:]:
        task, family, method, *_ = text.split()
        if task in "DR" and family == "fixed":
            for b in (32, 128):
                table[task, b] = method
    require(
        [table[t, b] for t, b in product(TASKS, (32, 128))]
        == ["W16", "T16", "P16", "W16", *["U4"] * 4],
        "historical controls",
    )
    return table


FIXED = anchors()


def control(c, ref):
    return FIXED[c.task, c.b] if ref == "fixed" else ref


def gain(c, name="C16", ref="T16"):
    return c.payoff(name) - c.payoff(control(c, ref))


def relative(c, name="C16", ref="T16"):
    return Fraction(gain(c, name, ref), c.span or 1)


def severe(c):
    return {"L": max(1, (c.span + 3) // 4), "F": 2, "D": 3, "R": 28}[c.task]


def unit(rows, fn):
    values = {}
    for c in rows:
        values.setdefault(c.i, []).append(fn(c))
    return [st.mean(v) for v in values.values()]


def count(items):
    cases = list(items)
    return len(cases), len({c.i for c in cases})


def stats(rows, ref):
    group = unit(rows, lambda c: relative(c, ref=ref))
    mean = st.mean(group)
    std = st.stdev(group) / math.sqrt(len(group))
    return mean, std, group


def ratio(rows, field):
    def amount(code):
        return sum(getattr(c.trials[code], field) for c in rows)

    return Fraction(amount("C16"), amount("T16"))


class Report:
    def __init__(self):
        self.data = {}
        self.pass_all = True

    def write(self, name, header, *items):
        text = self.data.setdefault(name + ".tsv", header.replace(" ", "\t") + "\n")
        values = [
            f"{float(x):.9f}" if isinstance(x, (float, Fraction)) else str(x)
            for x in items
        ]
        require(len(header.split()) == len(values), name)
        self.data[name + ".tsv"] = text + "\t".join(values) + "\n"

    def gate(self, category, group, value, passed):
        self.write(
            "gates", "check group observed pass", category, group, value, int(passed)
        )
        self.pass_all &= passed

    def pair(self, t, rows, ref, setting="all"):
        mean, std, group = stats(rows, ref)
        changed = count(
            c
            for c in rows
            if c.trials["C16"].action != c.trials[control(c, ref)].action
        )
        raw = [gain(c, ref=ref) for c in rows]
        good = count(c for c, x in zip(rows, raw, strict=True) if x >= severe(c))
        bad = count(c for c, x in zip(rows, raw, strict=True) if x <= -severe(c))
        worst = min(rows, key=lambda c: relative(c, ref=ref))
        nz = sum(x != 0 for x in group)
        interval = setting == "all" and ref in ("T16", "W16", "M16", "fixed", "Z")
        self.write(
            "pairs",
            "task ref setting decisions gain se lower upper raw nz sparse zero_variance changed changed_inputs wins losses severe_wins win_inputs severe_losses loss_inputs quarter_wins quarter_losses worst_raw worst_normalized worst_case",
            t,
            ref,
            setting,
            len(rows),
            mean,
            std,
            mean - 3.4 * std if interval else "-",
            mean + 3.4 * std if interval else "-",
            st.mean(raw),
            nz,
            int(nz < 8),
            int(std == 0),
            *changed,
            sum(x > 0 for x in raw),
            sum(x < 0 for x in raw),
            *good,
            *bad,
            sum(4 * gain(c, ref=ref) >= c.span > 0 for c in rows),
            sum(-4 * gain(c, ref=ref) >= c.span > 0 for c in rows),
            min(raw),
            relative(worst, ref=ref),
            f"{worst.i}-{worst.p}-{worst.v}-{worst.b}",
        )
        for i, key in enumerate(("decisions", "inputs")):
            n = len(rows) if i == 0 else len(group)
            k = changed[i]
            self.write(
                "risk",
                "task ref setting unit n changed severe_gain severe_loss gain_if_changed loss_if_changed",
                t,
                ref,
                setting,
                key,
                n,
                k,
                good[i] / n,
                bad[i] / n,
                good[i] / k if k else "-",
                bad[i] / k if k else "-",
            )
        return mean, std, group, good, bad

    def block(self, t, b, rows):
        for name in rows[0].trials:
            trials = [c.trials[name] for c in rows]
            repeat = 3 if name in ("T16", "C16") else 1
            calls = 0 if name == "Z" else sum(r.rows for r in trials)
            self.write(
                "costs",
                "task B method n repeats visits rows calls model_steps rollout probes decision_ns all_ns audit_ns",
                t,
                b,
                name,
                len(rows),
                repeat,
                sum(r.visits for r in trials),
                sum(r.rows for r in trials),
                calls,
                sum(r.steps for r in trials) if t in "LF" else "-",
                sum(r.moves for r in trials),
                sum(r.probes for r in trials),
                sum(r.ns for r in trials),
                sum(r.total_ns for r in trials),
                sum(r.audit for r in trials),
            )
            if name not in ("C16", "T16", "W16", "M16"):
                continue
            split = Counter(r.loss for r in trials)
            fields = [
                "admission",
                "unvisited",
                "pruned",
                "cut1",
                "cut2",
                "cut3",
                "cut4",
                "leader",
                "score",
                "hit",
            ]
            require(set(split) <= set(fields), "unknown cut")
            for stage in sorted(set().union(*(r.changes for r in trials))):
                changes = [x for r in trials for x in r.changes.get(stage, [])]
                self.write(
                    "quotes",
                    "task B tree comparison repriced closer farther mean_error_reduction",
                    t,
                    b,
                    name,
                    stage,
                    len(changes),
                    sum(x > 0 for x in changes),
                    sum(x < 0 for x in changes),
                    st.mean(changes) if changes else "-",
                )
            self.write(
                "cuts",
                "task B method " + " ".join(fields) + " proof pruned_runs opt_leads",
                t,
                b,
                name,
                *(split[k] for k in fields),
                sum(r.proof for r in trials),
                sum(r.pruned for r in trials),
                sum(
                    any(
                        (r.leaders >> a) & 1 and q == max(c.labels.values())
                        for a, q in c.labels.items()
                    )
                    for c, r in zip(rows, trials, strict=True)
                ),
            )
        for p, v in product([0, 1], repeat=2):
            cell = [c for c in rows if (c.p, c.v) == (p, v)]
            for name in [*cell[0].trials, "TC", "CT"]:
                regret = [max(c.labels.values()) - c.payoff(name) for c in cell]
                self.write(
                    "matrix",
                    "task B p v method raw_regret normalized_regret hits gain_vs_T",
                    t,
                    b,
                    p,
                    v,
                    name,
                    st.mean(regret),
                    st.mean(
                        Fraction(x, c.span or 1)
                        for c, x in zip(cell, regret, strict=True)
                    ),
                    regret.count(0),
                    st.mean(relative(c, name) for c in cell),
                )

        def avg(name):
            return st.mean(relative(c, name) for c in rows)

        a, both, y = avg("CT"), avg("C16"), avg("TC")
        self.write(
            "mechanism",
            "task B total CT_TT CC_CT TC_TT CC_TC interaction",
            t,
            b,
            both,
            a,
            both - a,
            y,
            both - y,
            both - a - y,
        )
        self.gate(
            "cell_time",
            f"{t}-{b}",
            ratio(rows, "ns"),
            ratio(rows, "ns") <= Fraction(6, 5),
        )
        self.gate(
            "cell_rows",
            f"{t}-{b}",
            ratio(rows, "rows"),
            ratio(rows, "rows") <= Fraction(21, 20),
        )

    def summarize(self, all_rows, times):
        base = {}
        improving = 0
        risks = [0, 0]
        by_task = {t: [r for r in all_rows if r.task == t] for t in TASKS}
        for t, rows in by_task.items():
            require(len(rows) == 32 * len(SETTINGS), "family size")
            for b in (32, 128):
                self.block(t, b, [r for r in rows if r.b == b])
            for ref in ["T16", "M16", "W16", "fixed", "Z"]:
                result = self.pair(t, rows, ref)
                if ref == "T16":
                    mean, std, x, good, bad = result
                    base[t] = mean, std
                    self.gate("floor", t, mean, mean >= -Fraction(1, 256))
                    self.gate("severe", t, bad[1], bad[1] <= 2)
                    risks = [
                        r + y - z for r, y, z in zip(risks, good, bad, strict=True)
                    ]
                    active = sum(r != 0 for r in x)
                    remaining = (sum(x) - max(x)) / 31
                    raw = sum(gain(c) for c in rows)
                    accepted = active >= 3 and remaining > 0 and raw > 0
                    improving += int(t != "D" and accepted)
                    self.write(
                        "breadth",
                        "task nonzero after_best_removed raw_total qualifies",
                        t,
                        active,
                        remaining,
                        raw,
                        int(accepted),
                    )
            self.pair(t, [c for c in rows if c.p], "Z", "informed")
            if t in "LF":
                self.pair(t, rows, "B4" if t == "L" else "AB")
            if t == "R":
                self.pair(t, rows, "W4")
            separate = [c for c in rows if control(c, "fixed") not in ("T16", "W16")]
            self.write(
                "distinct",
                "task n gain",
                t,
                len(separate),
                st.mean(relative(c, ref="fixed") for c in separate)
                if separate
                else "-",
            )
            if separate and len(separate) != len(rows):
                self.pair(t, separate, "fixed", "distinct")
            self.gate(
                "family_time",
                t,
                ratio(rows, "ns"),
                ratio(rows, "ns") <= Fraction(11, 10),
            )
            for i, n in enumerate(["setup_search", "search", "setup_labels", "labels"]):
                self.write(
                    "collection",
                    "task category ns",
                    t,
                    n,
                    sum(r[i + 1] for r in times if r[0] == t),
                )
        self.gate("multi", "LFR", improving, improving >= 2)
        for name, net in zip(("settings", "inputs"), risks, strict=True):
            self.gate("severe_net", name, net, net >= 0)
        for omit in ["", *TASKS]:
            names = TASKS.replace(omit, "")
            mean = st.mean(base[t][0] for t in names)
            se = math.sqrt(sum(base[t][1] ** 2 for t in names)) / len(names)
            self.write("aggregate", "tasks gain se", names, mean, se)
            if omit == "D":
                self.gate("net", names, mean, mean > max(se, 0.001))
        for b in [32, 128]:
            part = [c for c in all_rows if c.b == b]
            self.gate(
                "budget_time",
                b,
                ratio(part, "ns"),
                ratio(part, "ns") <= Fraction(11, 10),
            )
            gain_b = st.mean(relative(c) for c in part if c.task != "D")
            self.gate("budget_gain", b, gain_b, gain_b >= 0)
        tree = st.mean(
            relative(c, "CT") for c in all_rows if c.b == 128 and c.task != "D"
        )
        self.gate("tree", "LFR", tree, tree > 0)
        for ref in ["W16", "M16", "fixed"]:
            for taskset in (TASKS, "LFR"):
                change = st.mean(
                    relative(c, ref=ref) for c in all_rows if c.task in taskset
                )
                self.gate(ref, taskset, change, change >= 0)
        self.gate("advance", "all", int(self.pass_all), self.pass_all)
        return self.data
