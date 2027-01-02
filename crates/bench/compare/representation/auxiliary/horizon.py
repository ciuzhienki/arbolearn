"""Compare backups on fixed trees, allocations on fresh trees, and control."""

from statistics import fmean

from evidence import (
    HERE,
    STARTS,
    TASKS,
    TEST,
    count,
    estimate,
    number,
    objects,
    panel,
    require,
    rewards,
    run,
    score,
    table,
    work,
)

STUDY = HERE / "horizon"
VISITS = (8, 32, 128)
MODES = ("Base", "Plus", "Fill", "Centered")
POLICIES = (*MODES, "Base Q", "Fill Q")
TOL = 1e-10
D = tuple(sum(0.97**i for i in range(h)) for h in range(17))


def close(x, y):
    require(abs(number(x) - number(y)) <= TOL, (x, y))


def vector(v, n):
    require(len(v) == n, "width")
    for x in v:
        number(x)


def maximum(q):
    return max(range(len(q)), key=q.__getitem__)


def separated(q):
    top, second = sorted(q, reverse=True)[:2]
    return top - second > TOL


def switch(x, y):
    changed = maximum(x) != maximum(y)
    return changed, changed and separated(x) and separated(y)


def controls(task, rows):
    n = TASKS[task]
    require(len(rows) == TEST, "control roots")
    for row in rows:
        for k in ("steps", "q", "plus"):
            vector(row[k], n)
        for h, q, plus in zip(row["steps"], row["q"], row["plus"], strict=True):
            count(h, 16 if task == "Pendulum" else 1, 16)
            close(plus - q, D[h])
            if task == "Cart":
                close(q, D[h])
            else:
                require(q <= 0, "control cost")


def inspect(task, mode, rows, budget, m):
    n = TASKS[task]
    require(len(rows) == TEST, "diagnostic roots")
    for row in rows:
        count(row["play"], 0, n - 1)
        vector(row["q"], n)
        vector(row["visits"], n)
        count(sum(row["visits"]), budget, budget)
        for v in row["visits"]:
            count(v, 1, budget)
        fixed = row["fixed"]
        if mode != "Base":
            require(fixed is None, "unexpected fixed replay")
            continue
        close(fixed["residual"], 0.0)
        require(fixed["residual"] >= 0, "replay error")
        for k in ("length", "plus", "fill"):
            vector(fixed[k], n)
        for q, length, plus, fill in zip(
            row["q"], fixed["length"], fixed["plus"], fixed["fill"], strict=True
        ):
            require(1 <= length <= D[-1] + TOL, length)
            close(plus - q, length)
            if task == "Cart":
                close(q, length)
                require(q - TOL <= fill <= D[-1] + TOL, "survival")
            else:
                require(q <= 0, "positive cost return")
                close(fill, q + m * (D[-1] - length))


def validate(task, block):
    count(block["calibration"], 1024, 1024)
    m = number(block["mean"])
    require(m == 1 if task == "Cart" else m < 0, "reward")
    controls(task, block["control"])
    budgets = objects(block["budgets"], "budget", VISITS)
    for b, entry in budgets.items():
        count(b, 1, 128)
        modes = objects(entry["modes"], "mode", MODES)
        for k, arm in modes.items():
            diag = arm["inspection"]
            work(diag["work"], TEST, b)
            inspect(task, k, diag["rows"], b, m)
            require((arm["greedy"] is None) == (k in ("Plus", "Centered")), k)
            for fit in (arm["deployed"], arm["greedy"]):
                if fit is not None:
                    work(fit["work"], score(task, fit["score"]), b)
        budgets[b] = modes
    block["budgets"] = budgets


def read(raw=None):
    return panel(STUDY, 38_000_000, validate, raw, xz=True)


def mix(rows):
    return f"{sum(x > 0 for x in rows)}/{sum(x < 0 for x in rows)}"


def policy(block, b, name):
    key, sep, _ = name.partition(" ")
    return block["budgets"][b][key]["greedy" if sep else "deployed"]


def diff(blocks, b, name, control=8, other=None):
    return [
        [
            x - y
            for x, y in zip(
                rewards(policy(row, b, name)),
                rewards(policy(row, control, other or name)),
                strict=True,
            )
        ]
        for row in blocks
    ]


def effect(d):
    means = [fmean(row) for row in d]
    flat = [v for row in d for v in row]
    return [estimate(means), mix(means), mix(flat), f"{min(flat):.2f}"]


def change(task, blocks, name):
    levels = [
        fmean(fmean(rewards(policy(row, b, name))) for row in blocks) for b in VISITS
    ]
    return [
        f"{task} {name}",
        *(f"{x:.2f}" for x in levels),
        *effect(diff(blocks, 32, name)),
        *effect(diff(blocks, 128, name)),
    ]


def compare(task, blocks, name):
    pairs = [diff(blocks, b, name, b, "Base") for b in VISITS]
    both = [fmean(h) - fmean(l) for l, h in zip(pairs[0], pairs[-1], strict=True)]
    return [
        f"{task} {name}",
        *(x for pair in pairs for x in effect(pair)),
        estimate(both),
    ]


def adjacent(task, blocks, name):
    values = diff(blocks, 128, name, 32)
    base = diff(blocks, 128, "Base", 32)
    return [
        f"{task} {name}",
        *effect(values),
        estimate([fmean(y) - fmean(x) for x, y in zip(base, values, strict=True)]),
    ]


def interaction(blocks, budget):
    fill = diff(blocks, budget, "Fill Q", budget, "Fill")
    base = diff(blocks, budget, "Base Q", budget, "Base")
    return estimate([fmean(y) - fmean(x) for x, y in zip(base, fill, strict=True)])


def roots(blocks, b):
    for block in blocks:
        group = block["budgets"][b]
        for rows in zip(*(group[k]["inspection"]["rows"] for k in MODES), strict=True):
            yield block["mean"], dict(zip(MODES, rows, strict=True))


def changes(items):
    exact, clear = zip(*items, strict=True)
    return f"{sum(exact)}/{sum(clear)}"


def diagnostic(task, blocks, b, mode):
    pairs = [(r["Base"], r[mode]) for _, r in roots(blocks, b)]
    fixed = mode.lower()
    return [
        f"{task} {b} {mode}",
        changes(switch(x["q"], x["fixed"][fixed]) for x, y in pairs),
        changes(switch(x["fixed"][fixed], y["q"]) for x, y in pairs),
        changes(switch(x["q"], y["q"]) for x, y in pairs),
        sum(x["visits"] != y["visits"] for x, y in pairs),
        sum(x["play"] != y["play"] for x, y in pairs),
        sum(x["play"] != maximum(x["q"]) for x, y in pairs),
        sum(y["play"] != maximum(y["q"]) for x, y in pairs),
    ]


def potential(task, blocks, b):
    rows = list(roots(blocks, b))
    pairs = [(r["Fill"], r["Centered"]) for _, r in rows]
    gaps = [
        max(
            abs(x - y - m * D[-1])
            for x, y in zip(row["Fill"]["q"], row["Centered"]["q"], strict=True)
        )
        for m, row in rows
    ]
    return [
        f"{task} {b}",
        sum(x["visits"] != y["visits"] for x, y in pairs),
        sum(x["play"] != y["play"] for x, y in pairs),
        changes(switch(x["q"], y["q"]) for x, y in pairs),
        sum(g > TOL for g in gaps),
        sum(
            g > TOL and x["visits"] == y["visits"]
            for g, (x, y) in zip(gaps, pairs, strict=True)
        ),
        f"{max(gaps):.3g}",
    ]


def common(task, blocks):
    rows = [r for block in blocks for r in block["control"]]
    return [
        task,
        2 * sum(sum(r["steps"]) for r in rows),
        *(x for same in [True, False] for x in suffix(rows, same)),
    ]


def suffix(rows, same):
    subset = [r for r in rows if (len(set(r["steps"])) == 1) == same]
    return [
        len(subset),
        changes(switch(r["q"], r["plus"]) for r in subset) if subset else "0/0",
    ]


def effort(task, blocks, b):
    groups = [row["budgets"][b] for row in blocks]
    return [
        f"{task} {b}",
        *(
            sum(group[k]["inspection"]["work"]["transitions"] for group in groups)
            for k in MODES
        ),
        *(pair_cost(blocks, b, k) for k in POLICIES),
    ]


def pair_cost(blocks, b, name):
    cost = [policy(row, b, name)["work"] for row in blocks]
    return " / ".join(str(sum(v[k] for v in cost)) for k in ("roots", "transitions"))


def tables(panel):
    cases = [(t, g, b) for t, g in panel.items() for b in VISITS]
    header = ["Task and Policy"]

    def names(b):
        return [f"Change at {b}", f"Blocks {b}", f"Starts {b}", f"Worst {b}"]

    yield table(
        [*header, *VISITS, *names(32), *names(128)],
        [change(t, g, k) for t, g in panel.items() for k in POLICIES],
    )
    yield table(
        [*header, "128 vs 32", "Blocks", "Starts", "Worst", "Relative to Base"],
        [adjacent(t, g, k) for t, g in panel.items() for k in POLICIES],
    )
    yield table(
        [*header, *names(8), *names(32), *names(128), "128 vs 8"],
        [compare(t, g, k) for t, g in panel.items() for k in POLICIES[1:]],
    )
    yield table(
        ["Task", *VISITS],
        [[task, *(interaction(g, b) for b in VISITS)] for task, g in panel.items()],
    )
    yield table(
        [
            "Task and Intervention",
            "Fixed",
            "Fresh vs Fixed",
            "Fresh",
            "Visits",
            "Play",
            "Base vs Q",
            "New vs Q",
        ],
        [diagnostic(*case, k) for case in cases for k in ("Plus", "Fill")],
    )
    yield table(
        [
            "Task and Visits",
            "Visits",
            "Play",
            "Q",
            "Large",
            "Same Visits",
            "Maximum Gap",
        ],
        [potential(*case) for case in cases],
    )
    yield table(
        ["Task", "Transitions", "Equal", "Equal Changes", "Unequal", "Unequal Changes"],
        [common(t, g) for t, g in panel.items()],
    )
    yield table(
        ["Task and Visits", *(f"Check {k}" for k in MODES), *POLICIES],
        [effort(*case) for case in cases],
    )


def write_rows(data, out):
    out.writerow(["task", "policy", "seed", "start", *VISITS])
    for t, g in data.items():
        for k in POLICIES:
            for row in g:
                for i in range(STARTS):
                    out.writerow(
                        [
                            t,
                            k,
                            row["seed"],
                            i,
                            *(rewards(policy(row, b, k))[i] for b in VISITS),
                        ]
                    )


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
