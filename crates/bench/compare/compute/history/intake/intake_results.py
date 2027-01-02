"""Keep every repeated condition in its law and give each family half the weight."""

import gzip
import math
from collections import Counter, defaultdict
from statistics import NormalDist, fmean, variance

from intake_data import BUDGETS, CLOCK, FAMILIES, PANEL, SCHEDULE, require, w

PRIMARY = {
    ("R", "K"): 0.0005,
    ("R", "U6"): 0.0,
    ("R", "U9"): 0.0,
    ("R", "avg"): 0.0,
    ("R", "single"): 0.0,
    ("R", "D"): -0.0005,
    **{("D", k): 0.0005 for k in ("I", "Y", "B", "A", "H", "local")},
}
EXTRA = (
    ("R", "X"),
    ("R", "H"),
    ("R", "local"),
    ("D", "AD"),
    ("D", "YD"),
    ("D", "I7"),
    ("D", "T19"),
    ("Y", "I"),
    ("T19", "N19"),
    ("T19", "H"),
    ("T19", "local"),
    ("N19", "H"),
)
VIEWS = ("changed", "smooth", "anchors", "minus", "plus")
EPS = 1e-10
Z = NormalDist().inv_cdf(1 - 0.05 / len(PRIMARY))


def view(rows, key):
    if key in ("minus", "plus"):
        return [x for x in rows if x.sign == (-1 if key == "minus" else 1)]
    return [x for x in rows if bool(x.sign) == (key != "smooth")]


def value(row, method, key):
    return row.values[method][int(key == "anchors")]


def paired(groups):
    scales = [variance(xs) / len(xs) for xs in groups]
    return fmean(fmean(xs) for xs in groups), math.sqrt(math.fsum(scales)) / len(groups)


def summarize(rows, n):
    require(len(rows) == n * 48, "expected 24 cells per law")
    identities = {(x.cell, x.index, x.schedule, x.sign) for x in rows}
    require(len(identities) == len(rows), "duplicate cells")
    matrix = [
        ("family", "visible", "updates", "schedule", "view", "n", *rows[0].values)
    ]
    effects = [
        (
            "first",
            "second",
            "view",
            "outcomes",
            "laws",
            "mean",
            "se",
            "declines",
            "severe",
            "affected_laws",
            "worst",
        )
    ]
    cases = [
        (
            "first",
            "second",
            "view",
            "family",
            "visible",
            "updates",
            "schedule",
            "sign",
            "law",
            "first_value",
            "second_value",
            "change",
        )
    ]
    groups = defaultdict(list)
    for x in rows:
        groups[x.cell, x.schedule].append(x)
    for (cell, schedule), subset in sorted(groups.items()):
        for k in VIEWS[:3]:
            part = view(subset, k)
            matrix.append(
                (
                    *cell,
                    schedule,
                    k,
                    len(part),
                    *(fmean(value(x, m, k) for x in part) for m in rows[0].values),
                )
            )

    all_means, severe = {}, {}
    for a, b in (*PRIMARY, *EXTRA):
        for k in VIEWS:
            part = view(rows, k)
            deltas = [value(x, a, k) - value(x, b, k) for x in part]
            law = defaultdict(list)
            for x, diff in zip(part, deltas, strict=True):
                law[x.cell[0], x.index].append(diff)
            require(
                len(law) == n * 2
                and all(len(v) == len(part) // (2 * n) for v in law.values()),
                "incomplete pairs",
            )
            mean, se = paired([[fmean(law[f, i]) for i in range(n)] for f in FAMILIES])
            require(abs(mean - fmean(deltas)) < 1e-12, "stratum weights")
            index = deltas.index(min(deltas))
            worst = part[index]
            count = sum(d <= -0.025 + EPS for d in deltas)
            affected = sum(min(v) <= -0.025 + EPS for v in law.values())
            effects.append(
                (
                    a,
                    b,
                    k,
                    len(part),
                    len(law),
                    mean,
                    se,
                    sum(d < -EPS for d in deltas),
                    count,
                    affected,
                    deltas[index],
                )
            )
            cases.append(
                (
                    a,
                    b,
                    k,
                    *worst.cell,
                    worst.schedule,
                    worst.sign,
                    worst.index,
                    value(worst, a, k),
                    value(worst, b, k),
                    deltas[index],
                )
            )
            all_means[a, b, k] = (mean, se)
            severe[a, b, k] = count
    gates = [("track", "first", "second", "scope", "value", "threshold", "pass")]
    passed = {"R": True, "D": True}

    def check(a, b, scope, test, threshold):
        ok = test > threshold
        passed[a] &= ok
        gates.append((a, a, b, scope, test, threshold, int(ok)))

    for (a, b), target in PRIMARY.items():
        mean, se = all_means[a, b, "changed"]
        check(a, b, "lower", mean - Z * se, target)
    for a, b in (("R", "K"), ("D", "B")):
        for k in ("smooth", "anchors"):
            check(a, b, k, all_means[a, b, k][0], -0.001)
    for a, b in (("R", "K"), ("R", "D"), ("D", "local"), ("D", "H")):
        count = severe[a, b, "changed"]
        passed[a] &= count == 0
        gates.append((a, a, b, "severe", count, 0, int(count == 0)))
    changes = view(rows, "changed")
    for j, groups in ((0, FAMILIES), (2, BUDGETS)):
        for item in groups:
            test = fmean(
                x.values["R"][0] - x.values["K"][0]
                for x in changes
                if x.cell[j] == item
            )
            check("R", "K", str(item), test, 0.0)
    for b in ("H", "local"):
        estimate = all_means["T19", b, "changed"][0]
        gates.append(
            ("upper", "T19", b, "room", estimate, -0.0005, int(estimate > -0.0005))
        )
    for a, advance in passed.items():
        gates.append((a, a, "all", "advance", "", "", int(advance)))
    parts = [all_means["R", b, "changed"][0] for b in ("U6", "U9")]
    for term, schedule, p, q in zip(
        parts, SCHEDULE, ("U9", "U6"), ("U6", "U9"), strict=True
    ):
        direct = fmean(
            x.values[p][0] - x.values[q][0] for x in changes if x.schedule == schedule
        )
        require(abs(2 * term - direct) < 1e-12, "incorrect arrival window")
    require(
        abs(sum(parts) - all_means["R", "X", "changed"][0]) < 1e-12, "exchange identity"
    )
    return {
        name + ".tsv": w.text(data)
        for name, data in (
            ("matrix", matrix),
            ("effects", effects),
            ("cases", cases),
            ("decision", gates),
        )
    }


def usage(ns):
    """Subtract the shared prefix from the cumulative time of each branch."""
    require(len(ns) == 316 and min(ns) >= 0 and sum(ns) > 0, "clock shape")
    times = iter(ns)
    total = Counter(samples=sum(next(times) for _ in range(4)))

    def charge(prefix, shared):
        counts = [next(times) for _ in range(6)]
        require(
            all(x >= y for x, y in zip(counts[:2], prefix, strict=True)), "clock order"
        )
        if shared:
            total["train"] += counts[0] - prefix[0]
            total["snapshots"] += counts[1] - prefix[1]
        total.update(
            dict(zip(("average", "known", "unseen", "center"), counts[2:], strict=True))
        )

    for _ in range(2):
        elapsed = 0
        for t in BUDGETS:
            starts = [(next(times), next(times)) for _ in SCHEDULE]
            for end in (t - 84, t):
                sample = next(times)
                require(sample >= elapsed, "sample order")
                elapsed = sample
                charge((0, 0), end == 672)
            for p in starts:
                for _ in range(5):
                    charge(p, True)
        total["samples"] += elapsed
    require(next(times, None) is None, "clock tail")
    return total


def clocks(folder, name):
    total = Counter()
    with gzip.open(folder / f"{name}.time.gz") as stream:
        for _ in range(2 * PANEL[name]):
            total.update(usage(CLOCK.unpack(stream.read(CLOCK.size))))
        require(not stream.read(1), "extra clock data")
    return total


def budget(laws):
    prefixes = 2 * 672
    branches = 4 * 5 * (252 + 168)
    steps = prefixes + branches
    copies = steps // 28
    probe_caches = 4 * 3 * (9 + 6)
    paths = 4 * 12
    return [
        n * laws
        for n in (
            36120,
            2 * 672 * 30 + 4 * 2520,
            steps,
            steps * 30,
            20 * (2 + copies) + 4 * probe_caches,
            copies,
            paths * 90,
            paths * 19 * 132,
        )
    ]


def costs(env, totals):
    result = [
        (
            "panel",
            "laws",
            "uniforms",
            "labels",
            "steps",
            "online",
            "target",
            "copies",
            "pushes",
            "offline_neural",
            "scored_starts",
            "worker_s",
            "checks_s",
            *(k + "_s" for k in totals["development"]),
            "planner_s",
            "rank_s",
        )
    ]
    for name, size in PANEL.items():
        meta = env["panels"][name]
        result.append(
            (
                name,
                size * 2,
                *budget(size * 2),
                meta["scored_starts"],
                meta["seconds"],
                meta["checks_s"],
                *(totals[name][k] / 1e9 for k in totals["development"]),
                meta["plans_ns"] / 1e9,
                meta["rank_ns"] / 1e9,
            )
        )
    return w.text(result)
