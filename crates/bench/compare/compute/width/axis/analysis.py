"""One paired contrast per physical instance, with disjoint spending limits."""

import math
import statistics as st
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

from plan import BUDGETS, MODES, PRIORS, screen
from records import Case, Run, require

CONTRASTS = [
    (rule, s)
    for rule in ("T16", "Range", "Selected")
    for s in ("NPC" if rule == "T16" else "NP")
]


def critical():
    # For 31 degrees of freedom t = sqrt(31) tan(x) gives density proportional to cos(x)^30.
    def integral(x):
        i = x
        for n in range(2, 31, 2):
            i = ((n - 1) * i + math.sin(x) * math.cos(x) ** (n - 1)) / n
        return i

    lo, hi = 0, math.pi / 2
    target = integral(hi) * (1 - 0.05 / 21)
    for _ in range(60):
        mid = (lo + hi) / 2
        if integral(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(31) * math.tan(hi)


def table(rows):
    def fmt(x):
        return f"{x:.9f}" if isinstance(x, float) else str(x)

    return "".join("\t".join(map(fmt, row)) + "\n" for row in rows)


@dataclass
class Pair:
    case: Case
    key: tuple
    test: Run
    ref: Run

    def gain(self, last=False):
        return self.case.value(self.test.action, last) - self.case.value(
            self.ref.action, last
        )

    def delta(self, last=False):
        return self.gain(last) / self.case.width


def risk(pairs):
    changed = [r for r in pairs if r.test.action != r.ref.action]
    loss = [r for r in pairs if r.gain() * 10 <= -r.case.width]
    gain = [r for r in pairs if r.gain() * 10 >= r.case.width]

    def instances(group):
        return len({r.case.job.name for r in group})

    return (
        len(pairs),
        len(changed),
        sum(r.gain() != 0 for r in pairs),
        len(loss),
        len(gain),
        instances(pairs),
        instances(changed),
        instances(loss),
        len(loss) / len(changed) if changed else "NA",
        int(len(changed) < 20),
        min(r.delta() for r in pairs),
    )


RISK = "n switched changed_value severe_loss severe_gain cases switched_cases severe_cases conditional_loss sparse worst_delta"


def differences(cases, chosen, anchors):
    groups = defaultdict(list)
    for c in cases:
        family = c.job.family
        fixed = chosen[family]
        for mode, b, p in product(MODES, BUDGETS, PRIORS):
            key = (mode, b, p)
            role = (
                ("mover" if c.job.index % 2 else "other") if mode[0] == "P" else "all"
            )
            for ref in ("T16", "Selected", "G16", "Range", "Z"):
                control = fixed if ref == "Selected" else ref
                before = (
                    c.runs["Z", "N", 0, p] if ref == "Z" else c.runs[(control, *key)]
                )
                groups["Axis_vs", family, ref, mode, role].append(
                    Pair(c, key, c.runs[("Axis", *key)], before)
                )
            if mode != "N":
                for rule in screen(fixed):
                    groups["units", family, rule, mode, role].append(
                        Pair(c, key, c.runs[(rule, *key)], c.runs[rule, "N", b, p])
                    )
    header = "change family rule mode role"
    rows = [
        (
            header
            + " raw_delta delta gain_over_H reverse_delta diff_work diff_root "
            + RISK
        ).split()
    ]
    worst = [
        (
            header
            + " case visits prior ref_a test_a ref_return test_return ref_reachable test_reachable"
        ).split()
    ]
    grouped = defaultdict(list)
    switches = 0
    for key, ps in sorted(groups.items()):
        change, family, rule, mode, _ = key
        if change == "Axis_vs":
            grouped[rule, mode[0], family].extend(ps)
        elif rule == "Axis":
            switches += sum(r.test.action != r.ref.action for r in ps)
        raw = st.fmean(r.gain() for r in ps)
        delta = st.fmean(r.delta() for r in ps)
        rev = st.fmean(r.delta(True) for r in ps)
        work = sum(
            (r.test.rows, r.test.visits, r.test.moves, r.test.probes, r.test.reason)
            != (r.ref.rows, r.ref.visits, r.ref.moves, r.ref.probes, r.ref.reason)
            for r in ps
        )
        rows.append(
            (
                *key,
                raw,
                delta,
                delta / anchors[family],
                rev,
                work,
                sum(r.test.root != r.ref.root for r in ps),
                *risk(ps),
            )
        )
        bad = min(ps, key=lambda r: r.delta())
        if bad.gain() < 0:
            c = bad.case
            a, b = bad.ref.action, bad.test.action

            def reach(x, c=c):
                return ",".join(
                    f"{v}" for v in sorted({y[0] for y in c.labels[x].reachable})
                )

            worst.append(
                (
                    *key,
                    c.job.name,
                    *bad.key[1:],
                    a,
                    b,
                    c.value(a),
                    c.value(b),
                    reach(a),
                    reach(b),
                )
            )
    return grouped, switches, table(rows), table(worst)


def quality(cases):
    out = [
        [
            "family",
            "rule",
            "mode",
            "budget",
            "prior",
            "n",
            "return",
            "regret",
            "reverse_regret",
            "hit",
            "best_visited",
            "solved",
            "visits",
            "unused",
            "rows",
            "moves",
            "probes",
            "median_us",
            "mean_us",
            "peak_us",
        ]
    ]
    groups = defaultdict(list)
    for c in cases:
        for key, r in c.runs.items():
            groups[(c.job.family, *key)].append((c, r))
    for key, rows in sorted(groups.items()):
        total = len(rows)
        calls = [r for _, r in rows]
        values = [c.value(r.action) for c, r in rows]
        losses = [c.regret(r.action) for c, r in rows]
        reverse = [c.regret(r.action, True) for c, r in rows]
        best = sum(any(n and c.regret(a) == 0 for a, n, _ in r.root) for c, r in rows)
        times = [n / 1000 for r in calls for n in r.ns]
        visits = sum(r.visits for r in calls)
        out.append(
            (
                *key,
                total,
                st.fmean(values),
                st.fmean(losses),
                st.fmean(reverse),
                losses.count(0),
                best if key[1] != "Z" else "NA",
                sum(r.reason == "solved" for r in calls),
                visits,
                key[3] * total - visits,
                sum(r.rows for r in calls),
                sum(r.moves for r in calls),
                sum(r.probes for r in calls),
                st.median(times),
                st.fmean(times),
                max(times),
            )
        )
    return table(out)


def ledger(stages):
    out = [
        [
            "stage",
            "kind",
            "cases",
            "decisions",
            "repeats",
            "budget",
            "visits",
            "unused",
            "rows",
            "moves",
            "probes",
            "prepare_ns",
            "oracle_ns",
            "first_ns",
            "reverse_ns",
        ]
    ]
    for name, group in stages.items():
        for kind, cases in (("warm", group[:2]), ("study", group[2:])):
            runs = [r for c in cases for r in c.runs.values()]
            budget = sum(k[2] for c in cases for k in c.runs) * 2
            visits = sum(r.visits for r in runs) * 2
            out.append(
                (
                    name,
                    kind,
                    len(cases),
                    len(runs),
                    2,
                    budget,
                    visits,
                    budget - visits,
                    sum(r.rows for r in runs) * 2,
                    sum(r.moves for r in runs) * 2,
                    sum(r.probes for r in runs) * 2,
                    sum(c.prep for c in cases),
                    sum(c.oracle for c in cases),
                    sum(r.ns[0] for r in runs),
                    sum(r.ns[1] for r in runs),
                )
            )
    return table(out)


def effects(groups, switches, anchors):
    def scores(ps, b=None, last=False):
        blocks = defaultdict(list)
        for r in ps:
            if b is None or r.key[1] == b:
                uid, _, i = r.case.job.name.split(".")
                blocks[uid, int(i)].append(r.delta(last) / anchors[r.case.job.family])
        require(len(blocks) == 32, "unpaired contrast")
        return [st.fmean(blocks[k]) for k in sorted(blocks)]

    limit = critical()
    results = [
        (
            "ref mode family delta gain_over_H se lower upper constant gain32 gain128 reverse_gain row_ratio move_ratio time_ratio "
            + RISK
        ).split()
    ]
    gates = [
        ["ref", "mode", "family", "quality", "severe", "cost"],
        ("units", "PC", "RB", int(not switches), "NA", "NA"),
    ]
    passed = not switches
    for ref, mode in CONTRASTS:

        def ratios(family, ref=ref, mode=mode):
            ps = groups[ref, mode, family]
            return [
                sum(getattr(r.test, field) for r in ps)
                / sum(getattr(r.ref, field) for r in ps)
                for field in ("rows", "plays", "time")
            ]

        for scope in ("R", "B", "RB"):
            ps = [r for f in scope for r in groups[ref, mode, f]]
            x = scores(ps)
            mean = st.fmean(x)
            se = st.stdev(x) / math.sqrt(32)
            budget = [st.fmean(scores(ps, b)) for b in BUDGETS]
            reverse = st.fmean(scores(ps, last=True))
            work = [
                st.fmean(col) for col in zip(*(ratios(f) for f in scope), strict=True)
            ]
            hazard = risk(ps)
            n, _, _, loss, wins = hazard[:5]
            results.append(
                (
                    ref,
                    mode,
                    scope,
                    st.fmean(r.delta() for r in ps),
                    mean,
                    se,
                    mean - limit * se,
                    mean + limit * se,
                    int(se == 0),
                    *budget,
                    reverse,
                    *work,
                    *hazard,
                )
            )
            pooled = scope == "RB"
            if (ref, mode) == ("T16", "P"):
                good = (
                    (mean >= 0.03 and mean > se and min(budget) >= 0)
                    if pooled
                    else mean > 0
                )
            else:
                good = mean >= (-0.02 if pooled else -0.10)
            safe = (
                (loss - wins) * 200 <= n
                if pooled
                else (loss * 20 <= n and (loss - wins) * 100 <= n)
            )
            cost = (
                all(r <= cap for r, cap in zip(work, (1.02, 1.03, 1.05), strict=True))
                if pooled
                else work[2] <= 1.10
            )
            gates.append(
                (
                    ref,
                    mode,
                    scope,
                    int(good),
                    int(safe),
                    int(cost) if ref == "T16" else "NA",
                )
            )
            passed = passed and good and safe and (ref != "T16" or cost)
    gates.append(("advance" if passed else "stop", "all", "RB", "NA", "NA", "NA"))
    return table(results), table(gates)


def report(stages, choice):
    chosen, anchors, selected = choice
    cases = stages["a"][2:] + stages["b"][2:]
    grouped, switches, detail, worst = differences(cases, chosen, anchors)
    estimates, gates = effects(grouped, switches, anchors)
    return {
        "selection": selected,
        "ledger": ledger(stages),
        "quality": quality(cases),
        "effects": estimates,
        "detail": detail,
        "worst": worst,
        "gates": gates,
    }
