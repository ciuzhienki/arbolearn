"""Paired histories, fixed control boundaries, and measured cost coverage."""

import math
import statistics as st
import sys

from additive_design import (
    ALL_STOPS,
    EXTRA,
    HERE,
    PERIODS,
    ROWS,
    STOPS,
    TERMS,
    TRIALS,
    N,
    environment,
    require,
)
from check_additive import dates, inspect

STREAM = HERE.parents[1] / "stream"
sys.path.insert(1, str(STREAM))
from intervals import critical

PRIMARY = critical(N, 0.05)
CORRECTED = critical(N, 0.025 / 48)
MARGINAL = critical(N, 0.025)


def table(header, rows):
    names = header.split()
    require(len(set(names)) == len(names), "duplicate table field")
    lines = ["\t".join(names)]
    for row in rows:
        require(len(row) == len(names), "table width")
        lines.append(
            "\t".join(f"{x:.10f}" if isinstance(x, float) else str(x) for x in row)
        )
    return "\n".join(lines) + "\n"


def se(values):
    return st.stdev(values) / math.sqrt(len(values))


def delta(a, b):
    return a - b if abs(a - b) > 1e-10 else 0.0


def paired(sample, idx, read, budget):
    early, late, raw = [], [], []
    for row in sample:
        for i, k in enumerate(budget):
            b = row[0, STOPS[i], "L"]
            q = row[idx, k, read]
            raw.append(b[0] - q[0])
            (early if i == 0 else late).append(delta(b[1], q[1]))
    values = [(e + l) / 2 for e, l in zip(early, late, strict=True)]
    a, b = values[: N // 2], values[N // 2 :]
    ma, mb = st.fmean(a), st.fmean(b)
    mean, error = st.fmean(values), se(values)

    def tail(sign):
        x = [sign * d >= 0.10 for d in early]
        y = [sign * d >= 0.10 for d in late]
        both = sum(u and v for u, v in zip(x, y, strict=True))
        return sum(x), sum(y), both, sum(x) + sum(y) - both

    return {
        "raw": st.fmean(raw),
        "worst_raw": min(raw),
        "early": st.fmean(early),
        "late": st.fmean(late),
        "mean": mean,
        "se": error,
        "lower95": mean - PRIMARY * error,
        "low": mean - CORRECTED * error,
        "high": mean + CORRECTED * error,
        "first": ma,
        "second": mb,
        "shift": mb - ma,
        "block_se": math.hypot(se(a), se(b)) / 2,
        "worst": min(early + late),
        "wins": sum(z > 1e-10 for z in values),
        "losses": sum(z < -1e-10 for z in values),
        "severe": tail(-1),
        "large": tail(1),
    }


def admission(cells):
    def part(task):
        return {k[1:]: v for k, v in cells.items() if k[0] == task}

    c = part("Courier3")
    worst = min(c, key=lambda key: c[key]["mean"])
    gain = c[worst]["mean"]
    lower = min(r["lower95"] for r in c.values())
    wide = min(r["mean"] for r in part("Courier6").values())
    pairs = min(r["mean"] for r in part("Pairs3").values())
    losses = max(r["severe"][3] for r in cells.values())
    block = min(min(r["first"], r["second"]) for r in c.values())
    stop = min(min(r["early"], r["late"]) for r in c.values())
    eligible = (
        gain > 0.01
        and lower > 0
        and block > 0
        and stop > -0.01
        and min(wide, pairs) > -0.01
        and losses <= 2
    )
    return (*worst, gain, lower, block, stop, wide, pairs, losses, int(eligible))


class Report:
    def __init__(self):
        self.data = {k: [] for k in TERMS}
        self.cost = {k: [] for k in TERMS}
        self.audit = []

    def add(self, task, req, out, clock):
        require(req["task"] == task, "pairing")
        sample, cost, checks = inspect(req, out, clock)
        self.data[task].append(sample)
        self.cost[task].append(cost)
        self.audit.append(checks)

    def policies(self):
        for task, sample in self.data.items():
            model = environment(task, False)
            for idx, name in enumerate(TRIALS):
                for k in ALL_STOPS if idx else STOPS:
                    for read in "LU":
                        rows = [r[idx, k, read] for r in sample]
                        values, scores, common, centered = zip(*rows, strict=True)
                        m, error = st.fmean(values), se(values)
                        yield (
                            task,
                            name,
                            k,
                            read,
                            len(values),
                            model.random,
                            model.top,
                            m,
                            error,
                            m - MARGINAL * error,
                            m + MARGINAL * error,
                            min(values),
                            st.fmean(scores),
                            st.fmean(common),
                            st.fmean(centered),
                        )

    def timing(self):
        for task, sample in self.cost.items():
            for idx, name in enumerate(TRIALS):
                for k in ALL_STOPS if idx else STOPS:
                    values = [r[idx, k] for r in sample]
                    yield (
                        task,
                        name,
                        k,
                        len(values),
                        *(st.median(x) for x in zip(*values, strict=True)),
                    )

    def coverage(self):
        for task, sample in self.cost.items():
            for idx, name in enumerate(TRIALS[1:], 1):
                for k, end in zip(STOPS, EXTRA, strict=True):
                    b_by_q = [r[0, k][1] / r[idx, k][1] for r in sample]
                    extra_by_q = [r[idx, end][1] / r[idx, k][1] for r in sample]
                    extra_by_b = [r[idx, end][1] / r[0, k][1] for r in sample]
                    buys = [r[idx, end][1] - r[idx, k][1] for r in sample]
                    yield (
                        task,
                        name,
                        k,
                        end,
                        len(sample),
                        st.median(b_by_q),
                        st.median(extra_by_q),
                        st.median(buys),
                        *st.quantiles(extra_by_b, n=4, method="inclusive"),
                        st.fmean(v >= 1 for v in extra_by_b),
                    )

    def traffic(self):
        for idx, name in enumerate(TRIALS):
            steps = ALL_STOPS if idx else STOPS
            captures = {d for t in steps for d in dates(t)}
            for k in steps:
                n = sum(i <= k for i in captures)
                yield (
                    name,
                    k,
                    392 if idx else 425,
                    392,
                    k // PERIODS[idx],
                    k,
                    2 * k,
                    ROWS * k,
                    256 * k,
                    0 if idx else 3 * k,
                    n,
                    n * 392,
                    ROWS,
                )

    def tables(self):
        require(
            all(len(v) == N for v in self.data.values()), "incomplete history group"
        )
        pairs = []
        cells = {}
        for t, sample in self.data.items():
            for idx, name in enumerate(TRIALS[1:], 1):
                for read in "LU":
                    for label, budget in (("equal", STOPS), ("extra", EXTRA)):
                        key = (t, name, read, label)
                        p = paired(sample, idx, read, budget)
                        cells[key] = p
                        pairs.append(
                            (
                                *key,
                                len(sample),
                                p["raw"],
                                p["worst_raw"],
                                p["early"],
                                p["late"],
                                p["mean"],
                                p["se"],
                                p["lower95"],
                                p["low"],
                                p["high"],
                                p["first"],
                                p["second"],
                                p["shift"],
                                p["block_se"],
                                p["worst"],
                                p["wins"],
                                p["losses"],
                                *p["severe"],
                                *p["large"],
                            )
                        )
        counts, peaks, flips = zip(*self.audit, strict=True)
        return {
            "summary.tsv": table(
                "control readout budget min_mean min_lower min_block min_stop wide_min pairs_min max_severe option",
                [admission(cells)],
            ),
            "pairs.tsv": table(
                "task control readout budget n mean_raw worst_raw early late mean se lower95 low high block_a block_b shift block_se worst wins losses loss_early loss_late loss_both loss_either gain_early gain_late gain_both gain_either",
                pairs,
            ),
            "policies.tsv": table(
                "task arm step readout n random oracle mean se low high worst score common_mse centered_mse",
                self.policies(),
            ),
            "costs.tsv": table(
                "task arm step n setup_ns train_ns fold_ns average_ns audit_ns build_last_ns build_mean_ns eval_last_ns eval_mean_ns",
                self.timing(),
            ),
            "coverage.tsv": table(
                "task control step extra n B_over_Q extra_over_Q bought_ns extra_over_B_q1 extra_over_B_q2 extra_over_B_q3 reaches_B",
                self.coverage(),
            ),
            "traffic.tsv": table(
                "fit step trained deployed copies current_calls successor_calls current_rows successor_rows extra_head_maps captures exported_f32 stop_eval_rows",
                self.traffic(),
            ),
            "checks.tsv": table(
                "runs evaluated_rows score_count max_error changed_actions",
                [
                    (
                        len(self.audit),
                        sum(counts),
                        sum(counts) * 8,
                        max(peaks),
                        sum(flips),
                    )
                ],
            ),
        }
