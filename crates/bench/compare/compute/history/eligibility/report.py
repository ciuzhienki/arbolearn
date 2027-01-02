"""Decision rules, paired estimates, and training costs."""

import math
from collections import Counter
from statistics import median

from audit import choose, groups
from design import (
    ARMS,
    FIXED,
    RATES,
    REQUIRED,
    STOPS,
    TASKS,
    TOL,
    dimension,
    mean,
    require,
    tsv,
)
from law import START, optimum, value

CONTROLS = ("H1", "H100", "H*", "A0", "Q", "C", "O", "Table")
BUFFERS = dict(zip(ARMS, (3, 4, 3, 1, 2, 2, 2, 1), strict=True))


def storage(t, arm, read):
    return dimension(t, arm) * (4 * BUFFERS[arm] + 8 * (read == "U"))


def cumulative(f, t):
    return sum(v.counts["cents"] for j, v in f.milestones.items() if j <= t) / (100 * t)


def differences(x, y):
    return [a - b if abs(a - b) > TOL else 0.0 for a, b in zip(x, y, strict=True)]


def estimate(changes):
    require(len(changes) == 64, "screen size")
    center = mean(changes)
    se = math.sqrt(mean([(v - center) ** 2 for v in changes]) / 63.0)
    return center, se, center - 3.6 * se, center + 3.6 * se


def qualifies(delta, controls, amount, valid):
    combined = [(a + b) * 0.5 for a, b in zip(*delta, strict=True)]
    center, se, _, _ = estimate(combined)
    blocks = [mean(combined[:32]), mean(combined[32:])]
    safety = [sum(v < -0.05 * amount for v in row) for row in delta]
    tests = [
        valid,
        all(mean(d) > 0 for d in delta),
        min(blocks) > 0,
        se > 0 and center > 0.02 * amount + se,
        max(safety) <= 3,
        all(x > 0 for x in controls),
    ]
    return blocks, safety, [int(x) for x in (*tests, all(tests))]


def columns(text):
    return [text.split()]


def phase(rows, task, arm, rate, group):
    for t in STOPS:
        cells = [v.milestones[t] for v in group if t in v.milestones]
        if not cells:
            continue
        counts = sum((Counter(c.counts) for c in cells), Counter())
        total = counts["interactions"]
        u = counts["updates"]
        live = counts["live"]
        ns = [median(col) for col in zip(*(v.clocks for v in cells), strict=True)]
        fields = (
            "uniform",
            "nongreedy",
            "resets",
            "prior",
            "terminals",
            "wins",
            "clipped",
            "capped",
            "states",
            "pairs",
            "demand0",
            "demand1",
            "demand2",
            "demand3",
            "demand4",
        )
        rows.append(
            (
                TASKS[task],
                arm,
                RATES[ARMS.index(arm)][rate],
                t,
                len(cells),
                total,
                u,
                live,
                *(counts[f] for f in fields),
                *(round(v) for v in ns),
            )
        )


def compare(panels):
    selected, invalid, frozen, dev = choose(panels["develop"])
    grouped = groups(panels["screen"])
    policies = columns(
        "task arm eta read selected stop start shortfall live regret hit gap reward bytes"
    )
    paired = columns(
        "task left right measure stop mean se lower upper fraction losses severe historical tail worst"
    )
    gate = columns(
        "task uniform optimal opportunity half1 half2 bad1 bad2 bad_any valid stops halves gain risk controls pass online cheaper"
    )
    events = columns(
        "task arm eta through fits samples updates live uniform nongreedy resets previous terminals wins clipped capped states pairs d0 d1 d2 d3 d4 train_ns average_ns last_ns export_ns uniform_ns"
    )
    for (t, arm, k), group in sorted(grouped.items()):
        phase(events, t, arm, k, group)
    for t, task in enumerate(TASKS):
        configs = selected[t] | FIXED
        optimal, _, amount = optimum(t)
        uniform = value(t, None)[START[t]]
        available = {}
        invalid_choices = set()
        for key, (arm, k, read) in configs.items():
            if key == "H*":
                available[key] = available[arm]
                continue
            group = grouped[t, arm, k]
            require([f.index for f in group] == list(range(1, 65)), "unpaired group")
            if (t, key) in invalid or any(f.error for f in group):
                invalid_choices.add(key)
                available[key] = None
                continue
            available[key] = group, read
            for view in ("L", "U") if key not in FIXED else ("L",):
                for stop in STOPS:
                    scores = [f.milestones[stop].metrics[view] for f in group]
                    metrics = [mean(a) for a in zip(*scores, strict=True)]
                    metrics.append(mean([cumulative(f, stop) for f in group]))
                    policies.append(
                        (
                            task,
                            key,
                            RATES[ARMS.index(arm)][k],
                            view,
                            int(read == view),
                            stop,
                            *(f"{v:.9f}" for v in metrics),
                            storage(t, arm, view),
                        )
                    )
        contrasts = {}
        for left, right in [
            *(("A", x) for x in CONTROLS),
            ("Af", "Hf"),
            ("online", "H*"),
        ]:
            online = left == "online"

            def scores(key, stop, available=available, online=online):
                group, read = available[key]
                return [
                    cumulative(f, stop)
                    if online
                    else f.milestones[stop].metrics[read][0]
                    for f in group
                ]

            primary = "A" if online else left
            if not available[primary] or not available[right]:
                continue
            delta = [
                differences(scores(primary, stop), scores(right, stop))
                for stop in STOPS
            ]
            if not online:
                delta.append([(x + y) * 0.5 for x, y in zip(*delta, strict=True)])
            contrasts[(left, right)] = delta
            for stop, changes in zip((*STOPS, "both"), delta):
                stats = estimate(changes)
                low = sorted(changes)[:4]
                paired.append(
                    (
                        task,
                        primary,
                        right,
                        "reward" if online else "return",
                        stop,
                        *(f"{v:.10f}" for v in stats),
                        "-" if online else f"{stats[0] / amount:.9f}",
                        sum(x < 0 for x in changes),
                        "-" if online else sum(x < -0.05 * amount for x in changes),
                        "-"
                        if online
                        else sum(x < -(1 if t else 0.05) for x in changes),
                        f"{mean(low):.9f}",
                        f"{low[0]:.9f}",
                    )
                )
        if any(k in invalid_choices for k in REQUIRED):
            gate.append(
                (
                    task,
                    *(f"{v:.9f}" for v in (uniform, optimal[START[t]], amount)),
                    *["-"] * 5,
                    0,
                    *["-"] * 5,
                    0,
                    "-",
                    "-",
                )
            )
            continue
        changes = contrasts["A", "H*"][:2]
        controls = [mean(contrasts["A", r][-1]) for r in ("A0", "C", "O")]
        half, bad, tests = qualifies(changes, controls, amount, True)
        both = sum(min(x, y) < -0.05 * amount for x, y in zip(*changes, strict=True))
        online = int(all(mean(d) >= -TOL for d in contrasts["online", "H*"]))
        size = storage(t, "A", configs["A"][2])
        cheaper = [
            k
            for k in ("Q", "Table")
            if available[k]
            and storage(t, k, configs[k][2]) < size
            and mean(contrasts["A", k][-1]) <= TOL
        ]
        gate.append(
            (
                task,
                *(f"{v:.9f}" for v in (uniform, optimal[START[t]], amount, *half)),
                *bad,
                both,
                *tests,
                online,
                ",".join(cheaper) or "-",
            )
        )
    return {
        "selected": frozen,
        "development": dev,
        "matrix": tsv(policies),
        "paired": tsv(paired),
        "gate": tsv(gate),
        "segments": tsv(events),
    }


def costs(panels):
    counts = columns(
        "phase task arm fits failed interactions updates current live frozen heads frozen_heads copies adds eval_rows eval_heads"
    )
    failures = columns("phase task arm eta code count earliest latest")
    for panel, fits in panels.items():
        for t, label in enumerate(TASKS):
            for a, arm in enumerate(ARMS):
                group = [f for f in fits if (f.task, f.arm) == (t, arm)]
                missing = [f for f in group if f.error]
                for k, code in sorted({(f.rate, f.error) for f in missing}):
                    steps = [
                        f.failed_at for f in missing if (f.rate, f.error) == (k, code)
                    ]
                    failures.append(
                        (
                            panel,
                            label,
                            arm,
                            RATES[a][k],
                            code,
                            len(steps),
                            min(steps),
                            max(steps),
                        )
                    )
                raw = [m for f in group for m in f.milestones.values()]
                s = sum((Counter(m.counts) for m in raw), Counter())
                updates = [
                    sum(m.counts["updates"] for m in f.milestones.values())
                    for f in group
                ]
                reads = sum(
                    i >= t // 3 + j * t // 12
                    for i in updates
                    for t in STOPS
                    for j in range(9)
                )
                snapshots = 2 * sum(bool(m.metrics) for m in raw)
                frozen = s["live"] if arm == "H100" else 0
                counts.append(
                    (
                        panel,
                        label,
                        arm,
                        len(group),
                        len(missing),
                        s["interactions"],
                        s["updates"],
                        s["interactions"] + sum(f.error == 1 for f in group),
                        s["live"],
                        frozen,
                        s["current_heads"] + s["next_heads"],
                        frozen,
                        sum(1 + i // 100 for i in updates) if arm == "H100" else 0,
                        reads * dimension(t, arm),
                        snapshots * (13 if t else 11),
                        snapshots * (55 if t else 44),
                    )
                )
    return {"work": tsv(counts), "failures": tsv(failures)}
