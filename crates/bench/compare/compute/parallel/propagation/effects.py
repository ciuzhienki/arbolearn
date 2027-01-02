"""Equal case weights and shape-level sensitivity checks for trace timings."""

import math
from itertools import combinations
from statistics import fmean, geometric_mean, median

from jobs import PROBLEM, SHAPES, require


def group_effects(cases, mode):
    effects = []
    for group in range(len(SHAPES)):
        ratios = [c.ratio(mode) for c in cases if c.family == group]
        require(ratios and len(ratios) * len(SHAPES) == len(cases), "unbalanced shapes")
        effects.append(fmean(map(math.log, ratios)))
    return effects


def signs(effects):
    """Use subset sums, with the unchanged assignment always in the lower tail.

    At center h a sign flip reduces the sum exactly when the mean of
    the flipped values is at least h. The endpoints are order statistics
    of these subset means, including ties in the tail probabilities.
    """
    require(
        len(effects) == 8 and all(map(math.isfinite, effects)), "need eight effects"
    )
    means = sorted(
        fmean(subset)
        for k in range(1, len(effects) + 1)
        for subset in combinations(effects, k)
    )
    count = 2 ** len(effects)
    rank = count // 40

    def corrected(threshold):
        hits = 1 + sum(x >= math.log(threshold) for x in means)
        return min(1.0, 2 * hits / count)

    return (
        math.exp(fmean(effects)),
        math.exp(means[rank - 1]),
        math.exp(means[-rank]),
        corrected(1.0),
        corrected(0.85),
    )


def summaries(cases, repeated):
    by_id = {c.name: c for c in repeated}
    for precision in range(2):
        group = [c for c in cases if c.precision == precision and c.signal != "zero"]
        target = [c for c in group if c.signal in PROBLEM]
        a, b = (
            median(c.ratio("resident") for c in target if c.panel == p) for p in "ab"
        )
        upload = median(c.ratio("upload") for c in target)
        gm, lo, hi, p_one, p_cut = signs(group_effects(target, "resident"))
        signals = [
            geometric_mean(c.ratio("resident") for c in target if c.signal == signal)
            for signal in PROBLEM
        ]
        controls = [
            [c for c in group if c.signal == signal]
            for signal in ("dense", "flat", "tail")
        ]
        dense, flat, stress = (
            math.exp(fmean(group_effects(c, "resident"))) for c in controls
        )
        warm = math.exp(fmean(group_effects(group, "warm")))
        effect = max(a, b) <= 0.85 and upload < 1 and p_one <= 0.05
        safe = max(dense, flat, warm) <= 1.05 and stress <= 1.10
        recurrent = sum(
            1
            for c in cases
            if c.precision == precision
            and c.name in by_id
            and any(
                c.ratio(mode) > 1.25 and by_id[c.name].ratio(mode) > 1.25
                for mode in c.pairs
            )
        )
        yield (
            precision,
            a,
            b,
            upload,
            gm,
            lo,
            hi,
            p_one,
            p_cut,
            *signals,
            dense,
            flat,
            warm,
            stress,
            int(effect),
            int(safe),
            int(max(signals) > 1),
            recurrent,
        )


def sensitivity(cases):
    for precision in range(2):
        group = [c for c in cases if c.precision == precision and c.signal != "zero"]
        for name, mode, entries in (
            ("primary", "resident", [c for c in group if c.signal in PROBLEM]),
            ("primary", "upload", [c for c in group if c.signal in PROBLEM]),
            ("factorial", "warm", group),
            *(
                (signal, "resident", [c for c in group if c.signal == signal])
                for signal in ("dense", "flat", "tail", *PROBLEM)
            ),
        ):
            effects = group_effects(entries, mode)
            gm, lo, hi, _, _ = signs(effects)
            yield precision, name, mode, gm, lo, hi, *map(math.exp, effects)
