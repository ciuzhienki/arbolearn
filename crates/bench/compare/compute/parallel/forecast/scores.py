"""Choose fixed controls on development and screen paired effects by map."""

import math
import statistics as st
from itertools import combinations

from evidence import BUDGETS, JOBS, SEARCH, groups, quality

# Student quantile at 1 - 0.05 / (2 * 10), with 127 degrees of freedom.
CRITICAL = 2.856905219959192


def columns(*parts):
    return [" ".join(parts).split()]


def cell(v, b, m):
    return f"{'L' if m == 'F8' else v}{b}.{m}"


def select(rows):
    controls = {}
    table = columns("ceiling value family choices total_regrets selected")

    def pick(b, v, family, methods):
        totals = [sum(r.best - r.chosen for r in rows[m]) for m in methods]
        chosen = methods[totals.index(min(totals))]
        table.append(
            (b, v, family, ",".join(methods), ",".join(map(str, totals)), chosen)
        )
        controls[b, v, family] = chosen

    candidates = ["Z", "AL"]
    for b in BUDGETS:
        for v in "LN":
            searches = []
            for family, group in zip("TRUPWMKF", groups(32), strict=True):
                names = [cell(v, b, m) for m in group]
                searches.extend(names)
                pick(b, v, family, names)
            pick(b, v, "S", searches)
            candidates.extend(name for name in searches if name not in candidates)
        assert len(candidates) == (33 if b == 32 else 64)
        pick(b, "both", "C", candidates)
    return controls, table


def contrasts(selection):
    yield 1, "AN", "AL"
    for i, b in enumerate(BUDGETS, 2):
        yield i, "AN", selection[b, "both", "C"]
    for i, b in enumerate(BUDGETS, 4):
        yield i, selection[b, "N", "S"], selection[b, "L", "S"]


def errors(q, p):
    e = [x - y for x, y in zip(p, q, strict=True)]
    shift = st.fmean(e)
    comparable = credit = 0
    for i, j in combinations(range(32), 2):
        if q[i] != q[j]:
            comparable += 1
            d = (p[i] - p[j]) * (q[i] - q[j])
            credit += int(d > 0) + 0.5 * int(d == 0)

    def gap(x):
        a, b = sorted(x)[-2:]
        return b - a

    return (
        st.fmean(map(abs, e)),
        shift,
        st.fmean(abs(x - shift) for x in e),
        abs(gap(p) - gap(q)),
        credit,
        comparable,
    )


def paired(x, y):
    assert (x.best, x.span, x.address) == (y.best, y.span, y.address)
    return x.chosen - y.chosen


def blocks(gains):
    assert len(gains) % 32 == 0
    groups = [gains[i : i + 32] for i in range(0, len(gains), 32)]
    tails = [sum(max(0, -d) for d in sorted(row)[:2]) / 2 for row in groups]
    return list(map(st.fmean, groups)), tails, sum(min(row) <= -4 for row in groups)


def interval(scores, k):
    n = len(scores)
    sd = st.stdev(scores)
    avg = st.fmean(scores)
    half = k * sd / math.sqrt(n)
    return (
        avg,
        avg - half,
        avg + half,
        sd,
        st.fmean(scores[: n // 2]),
        st.fmean(scores[n // 2 :]),
    )


def gate(index, gain, tail, held):
    preserve = index in (2, 3)
    point, low, _, _, a, b = gain
    effect = (
        (low >= -0.125 and (not held or min(a, b) >= -0.125))
        if preserve
        else (point >= 0.125 and low > 0 and (not held or min(a, b) > 0))
    )
    # Zero observed loss meets the empirical margin. Risk remains unresolved.
    risk = (tail[2] <= 2 and tail[3] > 0 and (not held or max(tail[4:]) <= 2)) or (
        tail[0] == 0
    )
    return int(effect), int(risk)


def method_work(panel, name):
    rows = panel.rows[name]
    n = len(rows)
    v, b, m = SEARCH.get(name, (name[-1], 0 if name in ("DP", "Z") else 32, ""))
    flat = m.startswith("F")
    slots = b + 1 if m and not flat else 0
    paths = b // int(m[1]) if flat else 0
    read = (slots or paths or b) * n
    sink = panel.sinks[name]
    idle = sum(r.pad for r in rows)
    assert 0 <= idle <= sink <= read
    if slots:
        prior = sum(r.internal for r in rows)
    elif flat:
        prior = n * (b - paths + int(paths % 32 > 0))
    else:
        prior = n if name == "Z" else 0
    return (
        b,
        n * b,
        n * b - idle,
        sink - idle,
        idle,
        slots,
        paths,
        prior,
        read,
        read - sink,
        (read - sink) if v == "N" else 0,
        st.fmean(r.depth for r in rows),
    )


class Results:
    def __init__(self):
        self.tables = {
            "quality": columns(
                "panel method roots mean regret zero_span span ratio optimal lose4 quarter worst",
                "covered_fraction covers_opt missed within bias_best mae_best bias_play mae_play",
            ),
            "work": columns(
                "panel method budget paid live entering padding slots paths prior_rows value_rows live_values",
                "uncached_N depth",
            ),
            "latency": columns(
                "panel method batch_ns serve_1_ns serve_32_ns serve_1024_ns"
            ),
            "preparation": columns("panel item count total_ns median_ns"),
            "errors": columns(
                "panel method roots mae bias centered_mae gap_mae pair_credit comparable concordance"
            ),
            "relation": columns("panel mae_change return_change roots total_gain"),
            "sensitivity": columns(
                "pair proposal control sd_gain sd_tail half_gain_128 half_tail_128"
            ),
            "effects": columns(
                "panel pair proposal control maps gain low high tail tail_low tail_high all_zero_upper",
                "a_gain b_gain a_tail b_tail gain_pass tail_pass risk_resolved",
            ),
            "losses": columns(
                "panel pair proposal control down down4 maps_down4 quarter_down quarter_up worst seed",
                "state key action value control_action control_value best span",
            ),
            "context": columns("panel budget method mean_gain_AN down worst"),
            "routes": columns("panel one_step search c128_edges transitions_saved"),
        }
        self.stages = iter(("development", "validation", "blind"))
        self.selection = {}
        self.routes = (True, True)

    def forecasts(self, panel, stage):
        mae = []
        for name in ("AL", "AN"):
            scores = [errors(q, p) for q, p in panel.gaps[name]]
            mae.append([s[0] for s in scores])
            metrics = list(zip(*scores, strict=True))
            credit = math.fsum(metrics[4])
            total = sum(metrics[5])
            assert total > 0
            self.tables["errors"].append(
                (
                    stage,
                    name,
                    len(scores),
                    *map(st.fmean, metrics[:4]),
                    credit,
                    total,
                    credit / total,
                )
            )
        changes = [
            paired(x, y)
            for x, y in zip(panel.rows["AN"], panel.rows["AL"], strict=True)
        ]
        for category, predicate in [
            ("lower", lambda x, y: x < y),
            ("equal", lambda x, y: x == y),
            ("higher", lambda x, y: x > y),
        ]:
            for direction, sign in [("better", 1), ("equal", 0), ("worse", -1)]:
                group = [
                    d
                    for l, n, d in zip(*mae, changes, strict=True)
                    if predicate(n, l) and (d > 0) - (d < 0) == sign
                ]
                self.tables["relation"].append(
                    (stage, category, direction, len(group), sum(group))
                )

    def costs(self, panel, stage):
        clocks = panel.clocks
        self.tables["preparation"].append(
            (stage, "load", len(panel.loads), sum(panel.loads), st.median(panel.loads))
        )
        for item in ["build", "solve", "copy", "features", "cache", "switch", "board"]:
            ns = [r[item] for r in clocks]
            self.tables["preparation"].append(
                (stage, item, len(ns), sum(ns), st.median(ns))
            )
        for name in JOBS.values():
            self.tables["work"].append((stage, name, *method_work(panel, name)))
            prep = (
                ("solve",)
                if name == "DP"
                else (
                    ("features", "cache")
                    if name == "AN" or name.startswith("N")
                    else ()
                )
            )

            def total(r, n, method=name, parts=prep):
                setup = r["board"] if method == "liveN" else 0
                return (
                    r["build"]
                    + sum(r[p] for p in parts)
                    + (n + 31) // 32 * setup
                    + n * (r[method] - setup) / 32
                )

            self.tables["latency"].append(
                (
                    stage,
                    name,
                    st.median(r[name] for r in clocks),
                    *(st.median(total(r, n) for r in clocks) for n in (1, 32, 1024)),
                )
            )
            if not name.startswith("live"):
                self.tables["quality"].append((stage, name, *quality(panel.rows[name])))

    def update(self, stage, panel):
        assert stage == next(self.stages, None) and any(self.routes)
        assert (
            len(panel.maps)
            == {"development": 24, "validation": 48, "blind": 128}[stage]
        )
        assert len(panel.loads) == (2 if stage == "blind" else 1)
        panel.check()
        held = stage == "blind"
        self.forecasts(panel, stage)
        self.costs(panel, stage)
        rows = panel.rows
        if stage == "development":
            self.selection, self.tables["selection"] = select(rows)
        flags = []
        for i, left, right in contrasts(self.selection):
            delta = [paired(x, y) for x, y in zip(rows[left], rows[right], strict=True)]
            gain, tail, down4 = blocks(delta)
            if stage == "development":
                g, t = st.stdev(gain), st.stdev(tail)
                scale = CRITICAL / math.sqrt(128)
                self.tables["sensitivity"].append(
                    (i, left, right, g, t, g * scale, t * scale)
                )
                continue
            assert len(gain) == (128 if held else 48)
            gain, tail = (
                interval(array, CRITICAL if held else 1.0) for array in (gain, tail)
            )
            effect, risk = gate(i, gain, tail, held)
            flags.append(effect and risk)
            upper = 1 - 0.0025 ** (1 / len(panel.maps)) if tail[0] == 0 else "NA"
            panels = (*gain[4:], *tail[4:]) if held else ("NA",) * 4
            self.tables["effects"].append(
                (
                    stage,
                    i,
                    left,
                    right,
                    len(panel.maps),
                    *gain[:3],
                    *tail[:3],
                    upper,
                    *panels,
                    effect,
                    risk,
                    int(tail[3] > 0),
                )
            )
            where = delta.index(min(delta))
            a, b = rows[left][where], rows[right][where]
            self.tables["losses"].append(
                (
                    stage,
                    i,
                    left,
                    right,
                    sum(x < 0 for x in delta),
                    sum(x <= -4 for x in delta),
                    down4,
                    sum(
                        0 < r.span <= -4 * x
                        for r, x in zip(rows[left], delta, strict=True)
                    ),
                    sum(
                        0 < r.span <= 4 * x
                        for r, x in zip(rows[left], delta, strict=True)
                    ),
                    min(delta),
                    *a.address,
                    a.action,
                    a.chosen,
                    b.action,
                    b.chosen,
                    a.best,
                    a.span,
                )
            )
        if stage != "development":
            assert len(flags) == 5
            self.routes = (
                self.routes[0] and all(flags[:3]),
                self.routes[1] and all(flags[3:]),
            )
            charged = method_work(panel, self.selection[128, "both", "C"])[0]
            self.tables["routes"].append(
                (
                    stage,
                    *map(int, self.routes),
                    charged,
                    int(self.routes[0] and charged > 32),
                )
            )
            for b in BUDGETS:
                for name in dict.fromkeys(
                    [
                        cell("L", b, "T16"),
                        cell("N", b, "T16"),
                        self.selection[b, "L", "S"],
                        self.selection[b, "N", "S"],
                    ]
                ):
                    delta = [
                        paired(x, y)
                        for x, y in zip(rows["AN"], rows[name], strict=True)
                    ]
                    self.tables["context"].append(
                        (
                            stage,
                            b,
                            name,
                            st.fmean(delta),
                            sum(x < 0 for x in delta),
                            min(delta),
                        )
                    )
