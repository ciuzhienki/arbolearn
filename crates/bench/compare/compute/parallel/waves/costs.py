"""Compare measured points within one map geometry, without interpolation."""

from statistics import mean, median

from monitor import checked_samples
from records import ints, tree_bytes
from workload import MODES, NAMES, profiles, require

IDS = (0, 1, 2, 3, 4, 5, 10)


def workspace(w, b, n, method):
    # Model, reusable working arrays and temporary action output.
    s, p = (14113, 2) if w == 4 else (8193, 1)
    if method in (0, 6, 10):
        ranks = min(w, 4 if method == 10 and w == 32 else 16)
        cuts = 1 if ranks == 4 else 2 if b == 32 else 3
        tree = tree_bytes(w, b, n)
        model = s * (4 * (w + 2) + 8 * (w * (1 + p) + w + p))
        params = 4 * (13 + n * (3 + ranks + 2 * cuts)) + 24
        columns = n * (4 * (6 + 2 * w) + 8 * (3 + 2 * w + 2 * p + w * p))
        host = columns if method == 6 else 4 * n
        return (
            model,
            tree,
            tree + params + columns + (0 if method == 6 else 4 * n),
            host,
        )
    model = s * (16 * w + 12)
    if method in (4, 5):
        return model, 0, n * (12 + 4 * w + 8 * (b // (4 if method == 4 else 8))), 4 * n
    tree = n * (b + 1) * 36
    labels = 8 * n * (w + 2)
    return model, tree, tree + 12 * n + labels, labels if method > 6 else 4 * n


def launches(method, depth):
    if method in (0, 10):
        return 2
    if method in (4, 5):
        return 3
    if method == 6:
        return 1
    return (2 * depth + 2 if method in (2, 8) else 1) + int(method < 6)


def telemetry(data, runs, reveals):
    jobs = profiles(reveals)
    for (key, name), record in zip(jobs, data, strict=True):
        n = runs[key].params[2]
        first, second = record["result"].splitlines()
        tag, cell, mode, actions = first.split()
        method = IDS[MODES.index(name)]
        require(
            (tag, cell, mode) == ("profile", key, name)
            and ints(actions) == runs[key].actions[method],
            "load decisions",
        )
        tag, cell, mode, *fields = second.split()
        batches, start, stop, ns = map(int, fields)
        require(
            (tag, cell, mode) == ("load", key, name)
            and batches > 0
            and ns >= 2_600_000_000
            and abs(stop - start - ns) < 5_000_000
            and ns < record["wall_ns"],
            "load window",
        )
        idle, rows, stable = checked_samples(record, start, stop)
        yield (
            n,
            name,
            batches,
            record["wall_ns"],
            ns,
            batches * n * 1e9 / ns,
            len(rows),
            len(stable),
            idle[1],
            idle[2],
            max(r[2] for r in rows),
            mean(r[1] for r in stable),
            mean(r[3] for r in stable),
            mean(r[4] for r in stable),
        )


def costs(cells, latency, regret):
    for w, n in sorted({(w, n) for w, _, n in cells}):
        for c in (32, 128):
            ref = (w, c, n, 10)
            ceiling = tree_bytes(w, c, n)
            for i in IDS:
                feasible = []
                meet = []
                affordable = []
                for b in (32, 128):
                    index = (w, b, n, i)
                    if latency[index] <= latency[ref]:
                        feasible.append((regret[index], b))
                    if regret[index] <= regret[ref]:
                        meet.append((latency[index], b))
                    slots = workspace(w, b, n, i)[1]
                    if 0 < slots <= ceiling:
                        affordable.append((regret[index], b))
                missing = ("NA", "NA")
                yield (
                    w,
                    n,
                    c,
                    NAMES[i],
                    latency[ref],
                    regret[ref],
                    ceiling,
                    *min(feasible, default=missing),
                    *min(meet, default=missing),
                    *min(affordable, default=missing),
                )


def resident(cell_key, pair):
    w, b, n = cell_key
    for method in range(11):
        ns = median([t for run in pair for t in run.pairs[method]]) / 2
        forecast = b // (4 if method == 4 else 8) if method in (4, 5) else b + 1
        calls = launches(method, pair[0].layout[6])
        model, tree, scratch, host = workspace(w, b, n, method)
        yield (
            w,
            b,
            n,
            NAMES[method],
            ns,
            n * 1e9 / ns,
            n * b * 1e9 / ns,
            forecast * n,
            calls,
            1,
            host,
            tree,
            model,
            scratch,
            model + scratch,
        )
