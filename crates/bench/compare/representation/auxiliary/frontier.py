"""Reconstruct the held-out comparison and check every visit balance."""

from statistics import fmean

from evidence import (
    HERE,
    STARTS,
    TASKS,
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
from horizon import effect

STUDY = HERE / "frontier"
ARMS = (
    "Base",
    "Fill",
    "BaseQ",
    "FillQ",
    "BaseToFill",
    "FillToBase",
    "BaseOnce",
    "FillOnce",
    "TerminalOnce",
    "CutoffOnce",
    "Short",
    "Long",
    "RootOrder",
    "InsideOrder",
    "Even",
)
RECOMMEND = ("Base", "Fill", "Short", "Long", "RootOrder", "InsideOrder")
BUDGETS = (32, 128)


def validate(task, block):
    count(block["calibration"], 1024, 1024)
    m = number(block["mean"])
    require(m == 1 if task == "Cart" else m < 0, "calibration")
    budgets = objects(block["budgets"], "budget", BUDGETS)
    for b, entry in budgets.items():
        count(b, 32, 128)
        arms = objects(entry["arms"], "arm", ARMS)
        for k, arm in arms.items():
            n = score(task, arm["score"])
            a = arm["audit"]
            work(a["work"], n, b)
            fresh = a["work"]["transitions"]
            for key in ("cutoff", "terminal"):
                count(a[key], 0, b * n - fresh)
            require(a["terminal"] + a["cutoff"] + fresh == b * n, "visit total")
            count(a["mature"], 0, fresh)
            count(a["incomplete"], 0, a["mature"])
            count(a["unbalanced"], 0, 0 if b % TASKS[task] == 0 else n)
            count(a["ties"], 0, n)
            count(a["close"], a["ties"], n)
            count(a["changed"], 0, 0 if k in RECOMMEND else n)
            require(0 <= number(a["residual"]) <= 1e-9, "bad reconstruction")
            if task == "Pendulum":
                require(a["terminal"] == 0, "unexpected terminal")
            if k == "Even":
                require(a["incomplete"] == 0, "even coverage")
        if task == "Pendulum":
            for x, y in (("BaseQ", "TerminalOnce"), ("BaseOnce", "CutoffOnce")):
                for key in ("audit", "score"):
                    require(
                        arms[x][key] == arms[y][key],
                        "terminal intervention changed this task",
                    )
        budgets[b] = arms
    block["budgets"] = budgets


def read(raw=None):
    return panel(STUDY, 39_000_000, validate, raw)


def starts(block, b, k):
    return rewards(block["budgets"][b][k])


def pairs(g, b, k, ref="Base", low=None):
    return [
        [
            x - y
            for x, y in zip(starts(row, b, k), starts(row, low or b, ref), strict=True)
        ]
        for row in g
    ]


def contrast(g, b, k, ref="Base"):
    return estimate([fmean(r) for r in pairs(g, b, k, ref)])


def levels(t, g, k):
    return [
        f"{t} {k}",
        *(f"{fmean(fmean(starts(row, b, k)) for row in g):.2f}" for b in BUDGETS),
        *effect(pairs(g, 128, k, k, 32)),
        *(contrast(g, b, k) for b in BUDGETS),
    ]


def sensitivity(g, b, route, read):
    x, y = route
    u, v = read
    return [
        fmean(r) - fmean(s)
        for r, s in zip(pairs(g, b, x, y), pairs(g, b, u, v), strict=True)
    ]


def interaction(t, g):
    columns = []
    for factor in [
        (("FillQ", "Fill"), ("BaseQ", "Base")),
        (("FillQ", "FillToBase"), ("BaseToFill", "BaseQ")),
    ]:
        lo, hi = (sensitivity(g, b, *factor) for b in BUDGETS)
        columns.extend(
            [
                estimate(lo),
                estimate(hi),
                estimate([y - x for x, y in zip(lo, hi, strict=True)]),
            ]
        )
    return [t, *columns]


def costs(t, g, b, k):
    audit = [row["budgets"][b][k]["audit"] for row in g]
    n = sum(a["work"]["roots"] for a in audit)
    real = sum(a["work"]["transitions"] for a in audit)

    def total(key):
        return sum(a[key] for a in audit)

    return [
        f"{t} {b} {k}",
        n,
        real,
        *(f"{x / n:.2f}" for x in (real, total("terminal"), total("cutoff"))),
        f"{total('incomplete')} / {total('mature')}",
        total("unbalanced"),
        total("changed"),
        total("ties"),
        total("close"),
    ]


def tables(panel):
    header = [
        "Task and Variant",
        "32",
        "128",
        "128 vs 32",
        "Blocks",
        "Starts",
        "Worst",
        "Effect vs Base at 32",
        "Effect vs Base at 128",
    ]
    yield table(
        ["Task", "Comparison", "Effect", "Blocks", "Starts", "Worst"],
        [
            [
                "Cart",
                "Base 128 vs 32",
                *effect(pairs(panel["Cart"], 128, "Base", "Base", 32)),
            ],
            [
                "Pendulum",
                "Fill Q vs Base at 128",
                *effect(pairs(panel["Pendulum"], 128, "FillQ")),
            ],
        ],
    )
    for t, g in panel.items():
        yield table(header, [levels(t, g, k) for k in ARMS])
    yield table(
        [
            "Task",
            "Readout 32",
            "Readout 128",
            "Change",
            "Allocation 32",
            "Allocation 128",
            "Change",
        ],
        [interaction(t, g) for t, g in panel.items()],
    )
    yield table(
        [
            "Task and Visits",
            "Base to Fill vs Base Q",
            "Fill Q vs Base to Fill",
            "Fill to Base vs Base Q",
            "Fill Q vs Fill to Base",
            "Base Once vs Base Q",
            "Fill Once vs Fill Q",
        ],
        [
            [
                f"{t} {b}",
                *(
                    contrast(g, b, x, y)
                    for x, y in [
                        ("BaseToFill", "BaseQ"),
                        ("FillQ", "BaseToFill"),
                        ("FillToBase", "BaseQ"),
                        ("FillQ", "FillToBase"),
                        ("BaseOnce", "BaseQ"),
                        ("FillOnce", "FillQ"),
                    ]
                ),
            ]
            for t, g in panel.items()
            for b in BUDGETS
        ],
    )
    for t, g in panel.items():
        yield table(
            [
                "Task, Visits, and Variant",
                "Decisions",
                "New",
                "New per Decision",
                "Terminal",
                "Cutoff",
                "Omitted / Eligible",
                "Unequal",
                "Overrides",
                "Ties",
                "Close",
            ],
            [costs(t, g, b, k) for b in BUDGETS for k in ARMS],
        )


def write_rows(data, out):
    out.writerow(["task", "seed", "visits", "start", *ARMS])
    for t, g in data.items():
        for r in g:
            for b in BUDGETS:
                for i in range(STARTS):
                    out.writerow(
                        [t, r["seed"], b, i, *(starts(r, b, k)[i] for k in ARMS)]
                    )


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
