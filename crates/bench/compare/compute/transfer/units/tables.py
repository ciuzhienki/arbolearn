"""Paired development diagnostics. No validation or test samples enter these tables."""

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass

from verify import Model, Record, margin, require

from search import ARMS

ALPHA = 0.05 / 224
CRITICAL = statistics.NormalDist().inv_cdf(1 - ALPHA / 2)
CONTROLS = "direct", "step"


def upper(k, n):
    if k == n:
        return 1.0
    terms = [math.comb(n, i) for i in range(k + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(55):
        p = (lo + hi) / 2
        cdf = math.fsum(c * p**i * (1 - p) ** (n - i) for i, c in enumerate(terms))
        if cdf > ALPHA:
            lo = p
        else:
            hi = p
    return hi


def avg(row):
    return statistics.fmean(row)


def fmt(x):
    if isinstance(x, float):
        return f"{x:.8f}"
    return str(x)


def table(header, rows):
    return "".join("\t".join(map(fmt, row)) + "\n" for row in [header.split(), *rows])


@dataclass(frozen=True)
class Case:
    model: Model
    live: Record
    fresh: dict[str, Record]
    steps: dict[str, int]

    def decide(self, mode, arm):
        if arm == "direct":
            return int(self.model.log_odds > 0)
        if arm == "step":
            return int(self.live.one[1] > self.live.one[0])
        if mode == "fresh":
            return self.fresh[arm].played
        return int(self.delta(mode, arm) > 0)

    def delta(self, mode, arm):
        if mode == "replay":
            q = self.live.values[ARMS.index(arm)]
        else:
            q = self.fresh[arm].q
        slope = self.fresh[arm].scale if mode == "fresh" else self.live.scale
        return margin(self.model, q, slope)

    def regret(self, mode, arm):
        scores = self.model.score
        return max(scores) - scores[self.decide(mode, arm)]

    def physical(self, mode, arm):
        if arm in CONTROLS:
            return 0 if arm == "direct" else 4 if self.model.wet else 2
        return self.steps["raw" if mode == "replay" else arm]


def summary(key, cases, mode, arm):
    n = key[-1]
    regrets = [c.regret(mode, arm) for c in cases]
    calls = (
        n
        if arm not in CONTROLS
        else 0
        if arm == "direct"
        else 6
        if key[0] == "wet"
        else 2
    )
    ties = (
        sum(abs(c.delta(mode, arm)) <= 1e-12 for c in cases)
        if arm not in CONTROLS
        else "-"
    )
    return (
        *key,
        mode,
        arm,
        len(cases),
        avg(regrets),
        sum(x <= 1e-12 for x in regrets),
        sum(c.decide(mode, arm) != c.live.played for c in cases),
        ties,
        1 + calls,
        avg(c.physical(mode, arm) for c in cases),
    )


def contrast(key, cases, mode, policy, against):
    gains = [c.regret(mode, against) - c.regret(mode, policy) for c in cases]
    gain = avg(gains)
    half = CRITICAL * statistics.stdev(gains) / math.sqrt(len(gains))
    large = sum(x < -0.05 for x in gains)
    return (
        *key,
        mode,
        policy,
        against,
        gain,
        gain - half,
        gain + half,
        sum(x > 0 for x in gains),
        sum(x < 0 for x in gains),
        large,
        upper(large, len(gains)),
        max(0.0, -min(gains)),
    )


def path_effect(key, cases, policy):
    counts = []
    for mode in ("replay", "rescore", "fresh"):
        counts.append([c.decide(mode, policy) for c in cases])

    def flips(a, b):
        return sum(x != y for x, y in zip(counts[a], counts[b], strict=True))

    fixed_gain = avg(
        c.regret("replay", policy) - c.regret("rescore", policy) for c in cases
    )
    scale_gain = avg(
        c.regret("rescore", policy) - c.regret("fresh", policy) for c in cases
    )
    return (
        *key,
        policy,
        sum(c.fresh[policy].trace != c.live.trace for c in cases),
        sum(c.fresh[policy].scale != c.live.scale for c in cases),
        flips(0, 1),
        flips(1, 2),
        flips(0, 2),
        fixed_gain,
        scale_gain,
    )


def screen(groups):
    before = []
    after = []
    rows = []
    for key, cases in groups.items():
        actor, stride, n = key
        if stride != 2:
            continue
        for arm in ("zero", "covered"):

            def gain(mode, other, arm=arm, cases=cases):
                return avg(c.regret(mode, other) - c.regret(mode, arm) for c in cases)

            replay = gain("replay", "raw")
            live = gain("fresh", "raw")
            step = gain("fresh", "step")
            if n == 8:
                before.append(replay)
            after.append(min(live, step))
            rows.append((actor, n, arm, replay, live, step, min(live, step)))
    require(max(before) >= 0.001, "first screen did not pass")
    require(max(after) < 0.001, "unexpected pass of second screen")
    return table(
        "actuator visits policy replay_vs_live fresh_vs_live fresh_vs_step smaller_gain",
        rows,
    )


def costs(groups):
    # Include the initial development run and the native build repeated for parity.
    rows = []
    for label, arms in [("native", ("raw",)), ("repeat", ("raw",)), ("variant", ARMS)]:
        for actuator in ("dry", "wet"):
            visits = steps = trees = 0
            for (kind, _, n), cases in groups.items():
                if kind == actuator:
                    trees += len(cases) * len(arms)
                    visits += n * len(cases) * len(arms)
                    steps += sum(c.steps[arm] for c in cases for arm in arms)
            outcomes = 1 if actuator == "dry" else 2
            rows.append(
                (
                    label,
                    actuator,
                    trees,
                    visits,
                    steps,
                    52 * trees * outcomes,
                    2 * trees * outcomes,
                    7 * trees,
                )
            )
    return table(
        "phase actuator initial recurrent arrivals source_outcomes step_outcomes replay_passes",
        rows,
    )


def tables(groups):
    means = []
    tests = []
    attribution = []
    tuning = defaultdict(list)
    for key, cases in groups.items():
        for arm in CONTROLS:
            means.append(summary(key, cases, "control", arm))
        for mode in ("replay", "fresh"):
            for arm in ARMS:
                item = summary(key, cases, mode, arm)
                means.append(item)
                if arm != "covered":
                    tuning[key[0], key[-1], mode, arm].append(item[6])
            for arm in ("zero", "covered"):
                for base in ("raw", "step"):
                    tests.append(contrast(key, cases, mode, arm, base))
            tests.append(contrast(key, cases, mode, "covered", "zero"))
        for arm in ARMS:
            attribution.append(path_effect(key, cases, arm))
    ranks = []
    for actor, n, mode in dict.fromkeys(k[:3] for k in tuning):
        scores = [
            (avg(tuning[actor, n, mode, arm]), i, arm)
            for i, arm in enumerate(ARMS[:-1])
        ]
        for rank, (value, _, arm) in enumerate(sorted(scores), start=1):
            ranks.append((actor, n, mode, rank, arm, value))
    shared = "actuator stride visits "
    return {
        "summary.tsv": table(
            shared
            + "mode policy maps regret hits action_changes near_ties model_rows mean_steps",
            means,
        ),
        "contrasts.tsv": table(
            shared
            + "mode policy reference gain lower upper wins losses large large_upper worst_loss",
            tests,
        ),
        "paths.tsv": table(
            shared
            + "policy changed_tree changed_scale tree_flips scale_flips net_flips tree_gain scale_gain",
            attribution,
        ),
        "grid.tsv": table("actuator visits mode rank policy regret", ranks),
        "screen.tsv": screen(groups),
        "costs.tsv": costs(groups),
    }
