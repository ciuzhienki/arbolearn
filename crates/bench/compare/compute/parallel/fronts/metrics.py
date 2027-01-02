"""Paired scores and the two-stage gate. All differences use the locked conventional control."""

import math
import statistics as st
from itertools import chain

from capture import BUDGETS, STARTS, TASKS, groups
from replay import ROOTS, TURNS

CANDIDATES = "WMKF"


def multiplier():
    # For t_127 use x = sqrt(127) tan(theta). The density in theta is
    # proportional to cosine to power 126. Integrate it by parts.
    def integral(angle):
        v = angle
        for i in range(2, 127, 2):
            v = ((i - 1) * v + math.sin(angle) * math.cos(angle) ** (i - 1)) / i
        return v

    target = (1 - 0.05 / 32) * integral(math.pi / 2)
    lo, hi = 0.0, 10.0
    for _ in range(60):
        middle = (lo + hi) / 2
        if integral(math.atan(middle / math.sqrt(127))) < target:
            lo = middle
        else:
            hi = middle
    return hi


def choose(cells):
    chosen = {}
    table = [("task", "budget", "family", "settings", "total_regrets", "chosen")]
    for w, task in TASKS.items():
        families = groups(w)
        for b in BUDGETS:
            choices = [*families, tuple(chain.from_iterable(families[:4]))]
            for label, names in zip("TRUPWMKFC", choices, strict=True):
                totals = [sum(t.best - t.chosen for t in cells[w, b, m]) for m in names]
                winner = names[totals.index(min(totals))]
                chosen[w, b, label] = winner
                table.append(
                    (
                        task,
                        b,
                        label,
                        ",".join(names),
                        ",".join(map(str, totals)),
                        winner,
                    )
                )
    return chosen, table


def describe(rows, width):
    n = len(rows)
    assert all(0 <= t.missed <= t.best - t.chosen <= t.span for t in rows)
    regret = sum(r.best - r.chosen for r in rows)
    span = sum(r.span for r in rows)
    missed = sum(r.missed for r in rows)
    return (
        n,
        sum(t.chosen for t in rows) / n,
        regret / n,
        sum(not r.span for r in rows),
        span,
        regret / span if span else "NA",
        sum(r.chosen == r.best for r in rows),
        sum(r.chosen <= r.best - 4 for r in rows),
        sum(0 < r.span <= 4 * (r.best - r.chosen) for r in rows),
        max(r.best - r.chosen for r in rows),
        sum(r.count for r in rows) / (n * width),
        sum(r.missed == 0 for r in rows),
        missed / n,
        (regret - missed) / n,
        st.fmean(r.estimate - r.best for r in rows),
        st.fmean(abs(r.estimate - r.best) for r in rows),
        st.fmean(r.estimate - r.chosen for r in rows),
        st.fmean(abs(r.estimate - r.chosen) for r in rows),
    )


def work(rows, name, width, budget):
    n = len(rows)
    dp = name == "DP"
    horizon = TURNS[width]
    paths = budget // int(name[1:]) if name.startswith("F") else 0
    # DP and the direct prior are reused across budgets. Their work appears once.
    if dp or name == "Prior":
        charged = (
            n // STARTS * horizon * width * ROOTS[width]
            if dp and budget == BUDGETS[0]
            else 0
        )
        return (charged, charged, 0, 0, 0, 0, int(not dp), 0, 0)
    idle = sum(r.pad for r in rows)
    # Flat samples one prior per suffix step and reads the root only for a remainder.
    priors = (
        (budget - paths + int(paths % width > 0))
        if paths
        else st.fmean(r.internal for r in rows)
    )
    return (
        n * budget,
        n * budget - idle,
        idle,
        0 if paths else budget + 1,
        paths,
        paths if paths else budget + 1,
        priors,
        st.fmean(r.depth for r in rows),
        max(r.depth for r in rows),
    )


def difference(left, right):
    assert (left.best, left.span) == (right.best, right.span)
    gain = left.chosen - right.chosen
    net = int(0 < left.span <= -4 * gain) - int(0 < left.span <= 4 * gain)
    return gain, net


def intervals(delta, k):
    parts = [sum(delta[i : i + STARTS]) / STARTS for i in range(0, len(delta), STARTS)]
    n = len(parts)
    assert n in (48, 128) and len(delta) == n * STARTS
    half = st.stdev(parts) * k / math.sqrt(n)
    center = st.fmean(parts)
    return (
        center,
        center - half,
        center + half,
        st.fmean(parts[: n // 2]),
        st.fmean(parts[n // 2 :]),
    )


def gate(label, gain, risk, held):
    center, low, _, a, b = gain
    safe = risk[1] < risk[2] <= 0.01
    quality = center >= 0.125 and low > 0 and (not held or min(a, b) > 0)
    cost = label in ("K", "F") and low >= -0.125 and (not held or min(a, b) >= -0.125)
    return int(safe), int(quality and safe), int(cost and safe)


class Results:
    def __init__(self):
        def columns(*items):
            return [" ".join(items).split()]

        self.tables = {
            "quality": columns(
                "panel task budget method roots mean regret flat_roots span ratio",
                "optimal lose4 quarter worst covered_fraction covers_opt missed within",
                "bias_best mae_best bias_play mae_play",
            ),
            "work": columns(
                "panel task budget method paid live padding slots paths forecasts priors depth max_depth",
            ),
            "pairs": columns(
                "panel task budget family chosen control maps gain low high first second",
                "down down4 up4 mean_tail worst severe_down severe_up net net_low net_high zero_var net_risk_pass quality cost admitted_quality admitted_cost",
            ),
            "context": columns(
                "panel task budget family chosen control gain down severe_down severe_up normalized_gain",
            ),
            "worst": columns(
                "panel task budget family chosen control map root key span best action value c_action c_value",
            ),
            "gates": columns("panel task family quality cost"),
        }
        self.selected = {}
        self.passed = {}

    def update(self, stage, cells, requests, tasks):
        if stage == "development":
            self.selected, self.tables["selection"] = choose(cells)
        held = stage == "blind"
        k = multiplier() if held else 1.0
        for w in tasks:
            task = TASKS[w]
            keys = [
                (seed, x[j], x[j + 1])
                for width, seed, *x in requests
                if width == w
                for j in range(0, len(x), 2)
            ]
            passes = {label: [] for label in CANDIDATES}
            for b in BUDGETS:
                for name in ["Prior", "DP", *chain.from_iterable(groups(w))]:
                    rows = cells[w, b, name]
                    assert [r.address for r in rows] == keys
                    prefix = stage, task, b, name
                    self.tables["quality"].append((*prefix, *describe(rows, w)))
                    self.tables["work"].append((*prefix, *work(rows, name, w, b)))
                if stage == "development":
                    continue
                control = self.selected[w, b, "C"]
                reference = cells[w, b, control]
                for label in CANDIDATES:
                    m = self.selected[w, b, label]
                    left = cells[w, b, m]
                    alternatives = ["T16", *(self.selected[w, b, j] for j in "TRUP")]
                    for alternative in dict.fromkeys(alternatives):
                        base = cells[w, b, alternative]
                        dx, events = zip(
                            *(
                                difference(x, y)
                                for x, y in zip(left, base, strict=True)
                            ),
                            strict=True,
                        )
                        span = sum(x.span for x in base)
                        self.tables["context"].append(
                            (
                                stage,
                                task,
                                b,
                                label,
                                m,
                                alternative,
                                st.fmean(dx),
                                sum(v < 0 for v in dx),
                                events.count(1),
                                events.count(-1),
                                sum(dx) / span if span else "NA",
                            )
                        )
                    gain, risk = zip(
                        *(
                            difference(x, y)
                            for x, y in zip(left, reference, strict=True)
                        ),
                        strict=True,
                    )
                    effect = intervals(gain, k)
                    harms = intervals(risk, k)
                    flags = gate(label, effect, harms, held)
                    passes[label].append(flags[1:])
                    tail = sorted(gain)[: math.ceil(len(gain) / 20)]
                    prefix = stage, task, b, label, m, control
                    self.tables["pairs"].append(
                        (
                            *prefix,
                            len(gain) // STARTS,
                            *effect[:3],
                            *(effect[3:] if held else ["NA", "NA"]),
                            sum(x < 0 for x in gain),
                            sum(x <= -4 for x in gain),
                            sum(x >= 4 for x in gain),
                            st.fmean(tail),
                            min(gain),
                            risk.count(1),
                            risk.count(-1),
                            *harms[:3],
                            int(harms[1] == harms[2]),
                            *flags,
                            *(self.passed[w, label] if held else ("NA", "NA")),
                        )
                    )
                    i = gain.index(min(gain))
                    x, y = left[i], reference[i]
                    self.tables["worst"].append(
                        (
                            *prefix,
                            *keys[i],
                            x.span,
                            x.best,
                            x.action,
                            x.chosen,
                            y.action,
                            y.chosen,
                        )
                    )
            if stage != "development":
                for label, flags in passes.items():
                    assert len(flags) == 2
                    allowed = self.passed[w, label] if held else (True, True)
                    final = tuple(
                        int(a and b and prior)
                        for a, b, prior in zip(*flags, allowed, strict=True)
                    )
                    self.passed[w, label] = final
                    self.tables["gates"].append((stage, task, label, *final))

    def eligible(self):
        return [
            w for w in TASKS if any(any(self.passed[w, label]) for label in CANDIDATES)
        ]
