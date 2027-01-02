"""Post hoc control using the cached independent model and all fixed search settings."""

import gzip
import math
from collections import defaultdict

import panels
from inference import holm, paired, probability
from measure import render
from plan import require


def independent(path, data):
    """Read the saved r column and the audited labels in their original order."""
    models = defaultdict(panels.Metrics)
    for stage in ("blind-a", "blind-b"):
        for worker in (0, 1):
            with gzip.open(
                path / f"{stage}-{worker}.gz", "rt", encoding="ascii"
            ) as src:
                task = None
                for line in src:
                    if line.startswith("P\t"):
                        task = line.split()[1]
                    if line.startswith("R\t"):
                        fields = line.split()
                        r = list(map(float, fields[10].split(",")))
                        truth = list(map(float, fields[11].split(",")))
                        metric = models[task]
                        best = max(truth)
                        require(
                            best == data.best[task][len(metric.actions)],
                            "crossed audit labels",
                        )
                        action = r.index(max(r))
                        metric.actions.append(action)
                        metric.losses.append(best - truth[action])
    return models


def sign_p(wins, losses):
    """Exact conditional test for the direction among nonzero paired pool differences."""
    n = wins + losses
    low = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / (1 << n))


def quantile(m):
    low, high = 0.0, 12.0
    for _ in range(64):
        x = (low + high) / 2
        if probability(x, 255) > 0.05 / m:
            low = x
        else:
            high = x
    return high


def pairs(data, models):
    for t in panels.WIDTH:
        for k in ("cached", "sweep", "r", "first"):
            yield (t, 0, "-", k), models[t] if k == "r" else data.get((t, 0, 0), k)
    for cell in panels.CELLS:
        for method in sorted(set(panels.aliases(*cell[:2]).values())):
            yield (*cell, method), data.get(cell, method)


def evaluate(metric, control):
    require(len(metric.actions) == len(control.actions) == 2048, "paired roots")
    d = [a - b for a, b in zip(metric.losses, control.losses, strict=True)]
    raw = math.fsum(d) / len(d)
    d = [x if abs(x) > panels.EPS else 0.0 for x in d]
    values = [math.fsum(d[i : i + 8]) / 8 for i in range(0, len(d), 8)]
    a = math.fsum(values[:128]) / 128
    b = math.fsum(values[128:]) / 128
    stat = paired(values)
    se = math.sqrt(math.fsum((x - stat.mean) ** 2 for x in values) / (256 * 255))
    wins = sum(x < -panels.EPS for x in values)
    losses = sum(x > panels.EPS for x in values)
    changed = sum(a != b for a, b in zip(metric.actions, control.actions, strict=True))
    return (
        changed,
        wins,
        losses,
        math.fsum(metric.losses) / 2048,
        raw,
        a,
        b,
        stat.mean,
        se,
        stat.p,
        sign_p(wins, losses),
    )


def table(path, data):
    models = independent(path, data)
    results = {
        key: evaluate(m, data.get((key[0], 0, 0), "mean"))
        for key, m in pairs(data, models)
    }
    means = holm({k: v[-2] for k, v in results.items()})
    grid = holm({k: v[-2] for k, v in results.items() if k[1]})
    signs = holm({k: v[-1] for k, v in results.items()})
    require((len(grid), len(means)) == (434, 446), "test families")
    t = quantile(len(means))
    rows = []
    for key, v in results.items():
        *prefix, delta, se, p, sign = v
        rows.append(
            (
                *key,
                *prefix,
                delta,
                delta - t * se,
                delta + t * se,
                p,
                grid.get(key, "-"),
                means[key],
                sign,
                signs[key],
            )
        )
    return render(
        "task budget prior method changed win_pools loss_pools regret raw_delta a b delta lo hi p holm_grid holm_all sign_p sign_holm",
        rows,
    )
