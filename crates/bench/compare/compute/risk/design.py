"""The planned selection, paired intervals, and vetoes for the risk study."""

import math
import random
from statistics import NormalDist, fmean, stdev

BANDS = ("intermediate", "noisy", "rare", "delayed")
BOUNDS = ((0.8, 0.88), (0.35, 0.74), (0.002, 0.02), (0.12, 0.45))
TASKS = {"cliff": (0, 1), "bridge": (2, 3)}
CAPS = (96, 768)
BLIND = ("blind1", "blind2")
FIXED = ("0", "25", "50", "75")
FAMILIES = ("local", "plain", "joint")


def table(rows):
    def fmt(x):
        return f"{x:.9f}" if isinstance(x, float) else str(x)

    return "".join("\t".join(map(fmt, row)) + "\n" for row in rows)


def average(data, panels, bands, cap, name):
    """Pair bands within a draw and retain independence between panels."""
    result = []
    for panel in panels:
        groups = [data[panel, b, cap][name] for b in bands]
        if len(groups) == 1:
            result.extend((r[0], r[1]) for r in groups[0])
        else:
            result.extend(
                ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                for a, b in zip(*groups, strict=True)
            )
    return result


def select(data):
    refs = {}
    rows = [
        [
            "task",
            "cap",
            "readout",
            "split",
            "dev_return",
            "dev_goal",
            "val_return",
            "val_goal",
            "by_return",
            "by_goal",
        ]
    ]
    for task, bands in TASKS.items():
        for cap in CAPS:
            for family in FAMILIES:
                scores = {}
                for split in FIXED:
                    scores[split] = tuple(
                        fmean(values)
                        for panel in ("development", "validation")
                        for values in zip(
                            *average(data, [panel], bands, cap, family + split),
                            strict=True,
                        )
                    )
                winners = []
                for column in (0, 1):
                    ranked = sorted(FIXED, key=lambda k: (-scores[k][column], int(k)))
                    best = min(
                        ranked[:2], key=lambda k: (-scores[k][2 + column], int(k))
                    )
                    winners.append(best)
                refs[task, cap, family] = tuple(family + k for k in winners)
                for k in FIXED:
                    rows.append((task, cap, family, k, *scores[k], *winners))
    return refs, table(rows)


def tail(values):
    """Mean of the bottom 5%, giving fractional mass to the boundary case."""
    n, extra = divmod(len(values), 20)
    ordered = sorted(values)
    return (20 * sum(ordered[:n]) + extra * ordered[n]) / len(values)


def bounds(values, alpha):
    center = fmean(values)
    radius = (
        NormalDist().inv_cdf(1 - alpha / 2) * stdev(values) / math.sqrt(len(values))
    )
    return center, center - radius, center + radius


def percentile(values, alpha):
    ordered = sorted(values)
    i = int(len(ordered) * alpha / 2)
    return ordered[i], ordered[-i - 1]


def bootstrap(left, right, alpha, check_tail, count=4096):
    """Draw paired IDs with replacement. Recompute both tails for each sample."""
    n = len(left)
    dr = [a[0] - b[0] for a, b in zip(left, right, strict=True)]
    dg = [a[1] - b[1] for a, b in zip(left, right, strict=True)]
    rng = random.Random(0x516B17)
    returns, goals, tails = [], [], []
    for _ in range(count):
        sample = rng.choices(range(n), k=n)
        returns.append(sum(dr[i] for i in sample) / n)
        goals.append(sum(dg[i] for i in sample) / n)
        if check_tail:
            tails.append(
                tail([left[i][0] for i in sample]) - tail([right[i][0] for i in sample])
            )
    return (
        percentile(returns, alpha),
        percentile(goals, alpha),
        percentile(tails, alpha) if tails else ("NA", "NA"),
    )


def primary(data, refs):
    rows = [
        [
            "task",
            "cap",
            "group",
            "n",
            "reference",
            "delta_return",
            "normal_lo",
            "normal_hi",
            "boot_lo",
            "boot_hi",
            "delta_goal",
            "goal_lo",
            "goal_hi",
            "boot_goal_lo",
            "boot_goal_hi",
            "first_return",
            "second_return",
            "first_goal",
            "second_goal",
            "tail_delta",
            "tail_lo",
            "tail_hi",
            "severe_fixed",
            "severe_variable",
            "new_severe",
            "upper_if_zero",
            "gate",
        ]
    ]
    for task, pair in TASKS.items():
        for cap in CAPS:
            ref = refs[task, cap, "joint"][0]
            for bands in (pair, (pair[0],), (pair[1],)):
                pooled = len(bands) == 2
                label = "primary" if pooled else BANDS[bands[0]]
                a = average(data, BLIND, bands, cap, "jointu")
                b = average(data, BLIND, bands, cap, ref)
                n = len(a)
                dr = [x[0] - y[0] for x, y in zip(a, b, strict=True)]
                dg = [x[1] - y[1] for x, y in zip(a, b, strict=True)]
                panels = [
                    fmean(z[i : i + n // 2]) for z in (dr, dg) for i in (0, n // 2)
                ]
                alpha = 0.05 / 8 if pooled else 0.05
                ci_r, ci_g = bounds(dr, alpha), bounds(dg, alpha)
                rb, gb, tb = bootstrap(a, b, alpha, not pooled)
                detail = ["NA"] * 7
                if pooled:
                    passed = min(ci_r[1], ci_g[1], rb[0], gb[0], *panels) > 0
                else:
                    new = sum(x[0] < -1000 <= y[0] for x, y in zip(a, b, strict=True))
                    upper = 1 - 0.05 ** (1 / n) if new == 0 else "NA"
                    delta = tail([x[0] for x in a]) - tail([x[0] for x in b])
                    counts = [sum(x[0] < -1000 for x in group) for group in (b, a)]
                    detail = [delta, *tb, *counts, new, upper]
                    passed = (
                        min(*panels, delta) >= 0
                        and tb[0] > -1
                        and new == 0
                        and upper < 0.005
                    )
                rows.append(
                    (
                        task,
                        cap,
                        label,
                        n,
                        ref,
                        *ci_r,
                        *rb,
                        *ci_g,
                        *gb,
                        *panels,
                        *detail,
                        int(passed),
                    )
                )
    return table(rows)
