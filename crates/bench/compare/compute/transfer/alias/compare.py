"""Paired means by instructor quality, severe losses, and calibration costs."""

import math
import statistics as st
from functools import lru_cache
from itertools import combinations
from typing import NamedTuple

from common import (
    CASES,
    CONTRASTS,
    EVIDENCE,
    FRACTIONS,
    TUNING,
    policies,
    require,
)

Z = st.NormalDist().inv_cdf(1 - 0.025 / (2 * 34))
HOEFFDING = 6 / 7 * math.sqrt(math.log(2 * 34 / 0.05) / (2 * 768))
ERROR = 0.025 / 64
PAIRS = tuple(combinations(range(8), 2))


def row(*cells):
    return (
        "\t".join(f"{x:.9f}" if isinstance(x, float) else str(x) for x in cells) + "\n"
    )


class Trial(NamedTuple):
    query: int
    ranks: str
    points: int
    top: float
    fallback: int

    def pairs(self, goal):
        for i, j in PAIRS:
            a, b = self.ranks[i], self.ranks[j]
            x, y = (goal >> i) & 1, (goal >> j) & 1
            yield x + y if a == b else 2 * (x if a > b else y)


def trial(code):
    return Trial(
        -1 if code[0] == "-" else int(code[0], 16) % 8,
        code[1:9],
        int(code[9:11]),
        int(code[11]) / int(code[12]),
        int(code[13]),
    )


class Observation:
    def __init__(self, fields, chosen):
        self.seed = int(fields[0])
        self.case = fields[1]
        self.parts = tuple(map(int, fields[10]))
        self.goal = int(fields[12], 16)
        self.permutations = int(fields[13])
        self.support = [
            tuple(map(int, item.split("/"))) for item in fields[14].split(",")
        ]
        self.reads = int(fields[15])
        self.outputs = {
            plan[0]: trial(code)
            for plan, code in zip(policies(chosen), fields[16:], strict=True)
        }
        if chosen is not None:
            require(
                self["fixed"].query == self["local"].query,
                "different probes in the primary comparison",
            )

    def __getitem__(self, name):
        return self.outputs[name]


def selection(develop, validate):
    grid = row("policy", "develop", "validate", "top_develop", "top_validate")
    scores = {}
    for label in validate[0].outputs:
        scores[label] = sum(h[label].points for h in validate)
        grid += row(
            label,
            *(average(data, label) for data in (develop, validate)),
            *(st.fmean(h[label].top for h in data) for data in (develop, validate)),
        )
    chosen = {}
    text = row("source", "update", "quarters", "validation")
    for name in EVIDENCE:
        for mode in TUNING:
            prefix = f"{name}_{mode}_"
            q = max(FRACTIONS, key=lambda x: scores[prefix + str(x)])
            chosen[name, mode] = q
            text += row(name, mode, q, scores[prefix + str(q)] / (56 * len(validate)))
    return chosen, {"grid.tsv": grid, "selection.tsv": text}


def average(data, name):
    return st.fmean(h[name].points for h in data) / 56 if data else "-"


@lru_cache(maxsize=385)
def upper(count):
    require(0 <= count <= 384, "quality event count")
    if count == 384:
        return 1.0
    weights = [math.comb(384, i) for i in range(count + 1)]
    low, high = 0.0, 1.0
    for _ in range(55):
        p = (low + high) / 2
        tail = math.fsum(w * p**i * (1 - p) ** (384 - i) for i, w in enumerate(weights))
        if tail > ERROR:
            low = p
        else:
            high = p
    return high


def interval(delta, interaction=False):
    require(len(delta) == 768, "expected two panels")
    values = [d / 56 for d in delta]
    a, b = st.fmean(values[:384]), st.fmean(values[384:])
    high, low = values[::2], values[1::2]
    sd = math.sqrt((st.variance(high) + st.variance(low)) / 1536)
    mean = st.fmean(values)
    lo, hi = mean - Z * sd, mean + Z * sd
    bound = HOEFFDING * (2 if interaction else 1)
    direction = 0
    if sd and min(a, b, lo) > 0:
        direction = 1
    if sd and max(a, b, hi) < 0:
        direction = -1
    worst = delta.index(min(delta))
    return (
        mean,
        lo,
        hi,
        sd,
        mean - bound,
        mean + bound,
        a,
        b,
        st.fmean(high),
        st.fmean(low),
        sum(x > 0 for x in delta),
        delta.count(0),
        sum(x < 0 for x in delta),
        min(values),
        "ab"[worst // 384],
        worst % 384,
        direction,
    )


def comparison(data, left, right):
    delta = []
    wins = losses = 0
    for h in data:
        x, y = h[left], h[right]
        delta.append(x.points - y.points)
        for first, second in zip(x.pairs(h.goal), y.pairs(h.goal), strict=True):
            wins += first > second
            losses += first < second
    n = [sum(d < -4 for d in delta[i::2]) for i in (0, 1)]
    risks = [upper(c) for c in n]
    return delta, (wins, losses, *n, *risks, int(max(risks) < 0.05))


def inference(groups):
    main = row(
        "case",
        "first",
        "second",
        "mean",
        "lower",
        "upper",
        "se",
        "hoeffding_low",
        "hoeffding_high",
        "panel_a",
        "panel_b",
        "high",
        "low",
        "wins",
        "ties",
        "losses",
        "worst",
        "panel",
        "offset",
        "direction",
    )
    tail = row(
        "case",
        "first",
        "second",
        "pair_wins",
        "pair_losses",
        "severe_high",
        "severe_low",
        "upper_high",
        "upper_low",
        "below_limit",
    )
    primary = {}
    gain = reversal = True
    means = bounds = 0
    for condition, data in groups.items():
        require(
            len(data) == 768 and all(h.seed % 2 == i % 2 for i, h in enumerate(data)),
            "quality order",
        )
        for left, right in CONTRASTS:
            delta, risks = comparison(data, left, right)
            stats = interval(delta)
            main += row(condition, left, right, *stats)
            tail += row(condition, left, right, *risks)
            means += 1
            bounds += 2
            if left == "fixed":
                primary[condition] = delta
                if condition.endswith("_reuse"):
                    gain &= stats[-1] == 1 and bool(risks[-1])
                else:
                    reversal &= stats[-1] == -1
    for sensor in ("pair", "triple"):
        reuse, move = (primary[f"{sensor}_{x}"] for x in ("reuse", "move"))
        diff = [x - y for x, y in zip(reuse, move, strict=True)]
        stats = interval(diff, interaction=True)
        main += row(sensor + "_interaction", "reuse", "move", *stats)
        reversal &= stats[-1] == 1
        means += 1
    require(means == 34 and bounds == 64, "comparison family")
    return {
        "contrasts.tsv": main,
        "risks.tsv": tail,
        "decisions.tsv": row("benefit", "reversal") + row(int(gain), int(reversal)),
    }


def describe(groups):
    summary = row("case", "policy", "histories", "delivery", "top", "fallback")
    details = row(
        "case",
        "source",
        "retained",
        "histories",
        "before",
        "route_zero",
        "structure_zero",
        "joint",
        "fallback",
    )
    ambiguity = row(
        "case",
        "masks",
        "truth_in_set",
        "histories",
        "fixed",
        "local",
        "fixed_separates",
        "joint_separates",
        "value_separates",
    )
    split = row("case", "fallback", "histories", "share", "fixed", "local", "delta")
    for case, data in groups.items():
        for name in data[0].outputs:
            summary += row(
                case,
                name,
                len(data),
                average(data, name),
                st.fmean(h[name].top for h in data),
                sum(h[name].fallback for h in data),
            )
        summary += row(case, "all_rewards", len(data), 13 / 28, 1, 0)
        for k, name in enumerate(EVIDENCE):
            tuned = "joint" if name == "hits" else name
            before = "before" if name == "hits" else "before_" + name
            for slots in range(3):
                part = [h for h in data if h.parts[k] == slots]
                if part:
                    details += row(
                        case,
                        name,
                        slots,
                        len(part),
                        average(part, before),
                        average(part, "zero_" + name),
                        average(part, "zero_structure"),
                        average(part, tuned),
                        sum(h[tuned].fallback for h in part),
                    )
        for n in (1, 2, 3):
            for member in (0, 1):
                part = [
                    h
                    for h in data
                    if min(h.support[-1][1], 3) == n and h.support[-1][2] == member
                ]
                if part:
                    ambiguity += row(
                        case,
                        n if n < 3 else "many",
                        member,
                        len(part),
                        average(part, "fixed"),
                        average(part, "local"),
                        *(
                            sum((h.support[-1][-1] >> h[m].query) & 1 for h in part)
                            if n == 2
                            else "-"
                            for m in ("fixed", "joint", "value")
                        ),
                    )
        for flag in (0, 1):
            part = [h for h in data if h["fixed"].fallback == flag]
            x, y = average(part, "fixed"), average(part, "local")
            split += row(
                case,
                flag,
                len(part),
                len(part) / len(data),
                x,
                y,
                x - y if part else "-",
            )
    return {
        "summary.tsv": summary,
        "compression.tsv": details,
        "ambiguity.tsv": ambiguity,
        "fallback.tsv": split,
    }


def ledger(samples):
    costs = row(
        "panel",
        "histories",
        "cases",
        "source_steps",
        "source_probe_steps",
        "target_probe_steps",
        "reward_steps",
        "requested_rewards",
        "physical_rewards",
        "fits",
        "permutations_tried",
        "source_permutations",
        "target_permutations",
        "assignments",
        "value_branches",
        "value_filters",
        "value_assignments",
        "value_pair_scores",
        "pair_scores",
        "neural_calls",
    )
    for panel, data in samples.items():
        n = len({h.seed for h in data})
        setups = [h for h in data if h.case.endswith("reuse")]
        count = sum(h.reads for h in data)
        requests = sum(sum(a.query >= 0 for a in h.outputs.values()) for h in data)
        costs += row(
            panel,
            n,
            len(data),
            72 * n,
            72 * n,
            24 * len(setups),
            3 * count,
            requests,
            count,
            4 * n,
            128 * (3 * n + len(setups)),
            3 * n,
            sum(h.permutations for h in setups),
            sum(sum(s[0] for s in h.support) for h in setups),
            16 * len(data),
            sum(16 * h.support[-1][0] for h in data),
            sum(8 * h.support[-1][0] for h in data),
            16 * 28 * len(data),
            28 * sum(len(h.outputs) for h in data),
            0,
        )
    return costs


def summaries(samples):
    groups = {
        case: [h for tag in ("a", "b") for h in samples[tag] if h.case == case]
        for case in CASES
    }
    return {"costs.tsv": ledger(samples), **inference(groups), **describe(groups)}
