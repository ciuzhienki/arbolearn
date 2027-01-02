"""Compute the registered gates and descriptive costs from paired observations."""

from itertools import pairwise
from statistics import mean, median

from inputs import (
    BUDGETS,
    COMPARISONS,
    METHODS,
    PANELS,
    SIZES,
    TIMED,
    ints,
    profiles,
    require,
    sensors,
    workspace,
)
from score import decode, launches, metadata

FORMAT = {
    "paired": "b n method ref median_a median_b median lo hi changed cpu_flips max_abs pass",
    "host": "key table_ns solve_ns solve_bytes solve_edges features_ns init_ns pack_ns weight_ns upload_ns tree_setup_ns one_setup_ns full_ns nodes_ns distinct_ns one_ns lookup_ns recursive_ns t16_ns t4_ns f4_ns f8_ns",
    "shape": "key nodes unique levels successors covered best_covered missed_ticks within_ticks",
    "clocks": "b n method batch_ns roots_s steps_s steps network_rows mean_model_batch model_launches launches sync return_bytes reserved_bytes",
    "decisions": "b n method count return_ticks regret hits loss4 flips worst_flip loss4_t16 worst_t16 loss4_t4 worst_t4",
    "reuse": "b n method batches integrated_ns cold_fill_ns lookup_ns charged_ns",
    "load": "n method batches process_ns sustained_ns roots_s samples settled idle_pct idle_MiB peak_MiB busy_pct watts MHz max_ms",
}


def gate(x, y):
    require(len(x) == len(y) == 16 and min(x + y) > 0, "invalid paired groups")
    ratios = sorted(x + y)
    return median(x), median(y), median(ratios), ratios[6], ratios[25]


def primary(b, n, pair):
    for i, j in COMPARISONS:
        ratios = [
            [u / v for u, v in zip(r.pairs[i], r.pairs[j], strict=True)] for r in pair
        ]
        a, y, m, lo, hi = gate(*ratios)
        changes = sum(
            x != z
            for r in pair
            for x, z in zip(r.actions[i], r.actions[j], strict=True)
        )
        flips = sum(r.flips[k][0] for k in (i, j) for r in pair)
        err = max(max(r.errors[k]) for k in (i, j) for r in pair)
        ok = max(a, y) < 1 and hi < 0.9 and flips == changes == 0
        yield (
            b,
            n,
            METHODS[i],
            METHODS[j],
            a,
            y,
            m,
            lo,
            hi,
            changes,
            flips,
            err,
            int(ok),
        )


def shape(key, r):
    covered = []
    missed = []
    within = []
    for _, _, q, a, counts, *_ in r.roots:
        covered.append(sum(x > 0 for x in counts))
        best = max(v for v, c in zip(q, counts, strict=True) if c)
        missed.append(max(q) - best)
        within.append(best - q[a[0]])
    return (
        key,
        r.count,
        r.distinct,
        ",".join(map(str, r.levels)),
        r.children,
        mean(covered),
        missed.count(0),
        mean(missed),
        mean(within),
    )


def quality(b, n, pair, i):
    gains, losses = [], []
    relative = [[], []]
    flips = []
    for r in pair:
        if isinstance(i, int):
            actions = r.actions[i]
            flips.append(r.flips[i])
        elif i == "dp":
            actions = [t[2].index(max(t[2])) for t in r.roots]
        else:
            actions = [t[3][6 if i == "local" else 7] for t in r.roots]
        for k, (row, a) in enumerate(zip(r.roots, actions, strict=True)):
            q = row[2]
            gains.append(q[a])
            losses.append(max(q) - q[a])
            for l, ref in enumerate((8, 9)):
                relative[l].append(q[r.actions[ref][k]] - q[a])
    method = METHODS[i] if isinstance(i, int) else i
    severe = [v for s in relative for v in (sum(z >= 4 for z in s), max([0, *s]))]
    return (
        b,
        n,
        method,
        len(losses),
        mean(gains),
        mean(losses),
        losses.count(0),
        sum(x >= 4 for x in losses),
        sum(x[0] for x in flips),
        max([0, *[x[1] for x in flips]]),
        *severe,
    )


def allocation(r, i):
    _, b, n, _ = r.params
    if i in (8, 9, 10, 11):
        table, _, scratch, _ = workspace(32, b, n, (0, 10, 4, 5)[i - 8])
        return table + scratch
    return r.workspace[int(i in (6, 7, 12, 13, 15))]


def prices(b, n, pair):
    for i, method in enumerate(TIMED):
        ns = median([v for r in pair for v in r.pairs[i]]) / 2
        calls = launches(i, b, pair[0].depth)
        dispatch = (b + 1, pair[0].depth + 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1)[
            i
        ]
        roots = n if i < 14 else 0
        steps = roots * (32 if i in (6, 7, 12, 13) else b)
        rows = mean(r.rows(i) for r in pair)
        yield (
            b,
            n,
            method,
            ns,
            roots * 1e9 / ns,
            steps * 1e9 / ns,
            steps,
            rows,
            rows / dispatch if dispatch else 0,
            dispatch,
            calls,
            1,
            4 * roots,
            allocation(pair[0], i),
        )


def telemetry(data, runs, reveals):
    for (key, name), record in zip(profiles(reveals), data, strict=True):
        r = runs[key]
        n = r.params[2]
        setup, first, last = record["result"].splitlines()
        tag, cell, *fields = setup.split()
        require((tag, cell) == ("setup", key), "profile setup")
        metadata(fields, r.params)
        tag, cell, mode, actions = first.split()
        require(
            (tag, cell, mode) == ("profile", key, name)
            and ints(actions) == r.actions[METHODS.index(name)],
            "profile actions",
        )
        tag, cell, mode, *fields = last.split()
        batches, start, stop, ns = map(int, fields)
        require(
            (tag, cell, mode) == ("load", key, name)
            and batches > 0
            and ns >= 2_600_000_000
            and abs(stop - start - ns) < 5_000_000
            and record["wall_ns"] > ns,
            "profile interval",
        )
        idle, rows, settled = sensors.checked_samples(record, start, stop)
        gaps = [(z[0] - a[0]) / 1e6 for a, z in pairwise(rows)]
        require(50 <= median(gaps) <= 180 and min(gaps) > 1, "sensor buffering")
        yield (
            n,
            name,
            batches,
            record["wall_ns"],
            ns,
            batches * n * 1e9 / ns,
            len(rows),
            len(settled),
            idle[1],
            idle[2],
            max(x[2] for x in rows),
            mean(x[1] for x in settled),
            mean(x[3] for x in settled),
            mean(x[4] for x in settled),
            max(gaps),
        )


def table(key, rows):
    fields = FORMAT[key].split()
    lines = ["\t".join(fields)]
    for row in rows:
        require(len(row) == len(fields), f"columns in {key}")
        lines.append(
            "\t".join(
                format(x, ".10g") if isinstance(x, float) else str(x) for x in row
            )
        )
    return ("\n".join(lines) + "\n").encode("ascii")


def analyze(cases, payload, data, reveals):
    runs = decode(payload, cases)
    require(len({r.load for r in runs.values()}) == 1, "per-process weight loading")
    tables = {k: [] for k in FORMAT}
    for b in BUDGETS:
        for n in SIZES:
            pair = []
            for panel in PANELS:
                key = f"{panel}-32-{b}-{n}"
                r = runs[key]
                base = runs[f"{panel}-32-32-1024"]
                require(
                    all(
                        x[:3] == y[:3] and x[6] == y[6] and x[3][1] == y[3][1]
                        for x, y in zip(r.roots, base.roots[:n], strict=True)
                    ),
                    "different starts, model or label",
                )
                pair.append(r)
                tables["host"].append(
                    (
                        key,
                        *r.setup,
                        r.pack,
                        r.load if key == next(iter(cases)) else "NA",
                        r.transfer,
                        *r.workspace[7:],
                        *r.cpu,
                    )
                )
                tables["shape"].append(shape(key, r))
            tables["paired"].extend(primary(b, n, pair))
            for i in ("prior", "local", "dp", *range(len(METHODS))):
                tables["decisions"].append(quality(b, n, pair, i))
            clocks = list(prices(b, n, pair))
            tables["clocks"].extend(clocks)
            for i, j, k in ((4, 14, 5), (13, 15, 7)):
                run, fill, lookup = (clocks[l][3] for l in (i, j, k))
                for batches in (1, 10, 100):
                    tables["reuse"].append(
                        (
                            b,
                            n,
                            METHODS[i],
                            batches,
                            run,
                            fill,
                            lookup,
                            lookup + fill / batches,
                        )
                    )
    tables["load"].extend(sorted(telemetry(data, runs, reveals)))
    return {name + ".tsv": table(name, rows) for name, rows in tables.items()}
