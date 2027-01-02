"""Compare paired games, preserving the root, training seed and action identity."""

import math
from collections import defaultdict
from statistics import fmean, median

POSITIONS = [(g, k, t) for g in range(8) for t in range(3) for k in range(16)]
GAMES = [(g, k) for g in range(8) for k in range(16)]
FITS = 8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pairs(lock):
    candidate, cap, unrestricted, same = lock
    return {
        "noninferior": ("Mean4", "Mean"),
        "cap": (candidate, cap),
        "charged": (candidate, unrestricted),
        "shared": (candidate, same),
        "five": ("Mean4", "Plain4"),
        "prior": ("Mean4", "Prior"),
    }


def margin(left, right, noninferior):
    if noninferior:
        return 1.01 * right + 1e-7 - left
    return right - left - max(0.02 * right, 1e-6)


def median_interval(values):
    require(len(values) == 128 and all(map(math.isfinite, values)), "games")
    ranked = sorted(values)
    return ranked[46], median(ranked), ranked[81]


def risk():
    return 48 * sum(math.comb(128, j) for j in range(47)) / 2**128


def average(rows):
    return tuple(map(fmean, zip(*rows, strict=True)))


def summarize(rows, seeds):
    """Collapse decisions only after matching on seed and position."""
    require(len(set(seeds)) == len(seeds) == FITS, "training seeds")
    expected = {(s, *p) for s in seeds for p in POSITIONS}
    require(expected == rows.keys(), "missing, extra or misaligned evaluations")
    columns = []
    grouped = {}
    actions = {}
    by_seed = defaultdict(list)
    for g, k in GAMES:
        values = []
        for s in seeds:
            for t in range(3):
                key = (s, g, k, t)
                kl, tv, value, regret, move, prior, best = rows[key]
                actions[key] = move
                values.append((kl, tv, value, regret, 1 - prior, best))
                by_seed[s].append(kl)
        grouped[g, k] = average(values)
        columns.append(grouped[g, k])
    result = dict(
        zip(
            ("kl", "tv", "value", "regret", "changed", "best"),
            average(columns),
            strict=True,
        )
    )
    result["seeds"] = [fmean(by_seed[s]) for s in seeds]
    return result, grouped, actions


def sensitivity(rows, seeds, keep):
    by_game = {}
    for g, k in GAMES:
        subset = [
            rows[s, g, k, t][0] for t in range(3) if (g, k, t) in keep for s in seeds
        ]
        if subset:
            by_game[g, k] = fmean(subset)
    return by_game


def compare(tag, first, second, games, actions, retained):
    left, right = games[first], games[second]
    signs = []
    excess = []
    mover = []
    regret = []
    severe = 0
    for key in GAMES:
        x, y = left[key], right[key]
        signs.append(margin(x[0], y[0], tag == "noninferior"))
        excess.append(x[0] - y[0])
        severe += excess[-1] > max(0.1 * y[0], 1e-5)
        mover.append(x[2] - y[2])
        regret.append(y[3] - x[3])
    low, center, high = median_interval(signs)
    check = [
        margin(x, retained[second][k], tag == "noninferior")
        for k, x in retained[first].items()
    ]
    return {
        "left": first,
        "right": second,
        "low": low,
        "median": center,
        "high": high,
        "positive": low > 0,
        "severe": severe,
        "worst": max(excess),
        "tail": fmean(sorted(excess)[-13:]),
        "mean": -fmean(excess),
        "mover": fmean(mover),
        "regret": fmean(regret),
        "different": fmean(v != actions[second][k] for k, v in actions[first].items()),
        "kept_games": len(check),
        "sensitivity": median(check) if check else None,
    }


def analysis(raw, locks, seeds, keep):
    models, games, actions, reduced = {}, {}, {}, {}
    for name, entries in raw.items():
        models[name], games[name], actions[name] = summarize(entries, seeds)
        reduced[name] = sensitivity(entries, seeds, keep)
    comparisons = {
        tag: compare(tag, first, second, games, actions, reduced)
        for tag, (first, second) in pairs(locks).items()
    }
    return {"models": models, "contrasts": comparisons}, games


def verdict(a, b):
    result = {}
    require(len(a) == len(b) == 6 and a.keys() == b.keys(), "six contrasts")
    for tag in a:
        x, y = a[tag], b[tag]
        require((x["left"], x["right"]) == (y["left"], y["right"]), "selector drift")
        result[tag] = {
            "positive": min(x["low"], y["low"]) > 0,
            "risk_pass": max(x["severe"], y["severe"]) <= 12,
        }
    return result
