"""Verify how equal-prior order interacts with visit and transition ceilings."""

from statistics import fmean

from evidence import (
    BATCH,
    HERE,
    STARTS,
    TASKS,
    TEST,
    count,
    estimate,
    number,
    panel,
    require,
    rewards,
    run,
    score,
    table,
    work,
)

STUDY = HERE / "effort"
DEPLOY = {"Short": (32, None), "Capped": (128, 32), "Long": (128, None)}
ORDERS = ("Stable", "Shuffle")
NAMES = tuple(f"{level} {order}" for level in DEPLOY for order in ORDERS)


def accounting(task, row, n, budget, ceiling, fixed=False, *, max_rows=BATCH):
    calls = row["work"]
    work(calls, n, budget, max_rows=max_rows)
    width = TASKS[task]
    total, visits, stops = calls["transitions"], row["visits"], row["limited"]
    count(stops, 0, n if ceiling else 0)
    count(visits, (n - stops) * budget + stops * width, n * budget - stops)
    count(total, width * n, min(visits, n * (ceiling or budget)))
    if ceiling and not fixed:
        count(total, stops * ceiling + (n - stops) * width, ceiling * n)
        count(visits, (n - stops) * budget + stops * ceiling, n * budget - stops)
    for key in ("asymmetric", "ties"):
        count(row[key], 0, n)
        count(
            row["interrupted_" + key],
            max(0, row[key] - (n - stops)),
            min(stops, row[key]),
        )
    if task == "Cart":
        require(
            row["asymmetric"] == row["interrupted_asymmetric"], "two-action balance"
        )
    if fixed:
        count(calls["initial_batches"], n, n)
        count(calls["recurrent_batches"], total, total)


def validate_fixed(task, fixed):
    for stage in ("full", "matched"):
        block = fixed[stage]
        for order in ORDERS:
            accounting(
                task,
                block[order.lower()],
                TEST,
                128,
                128 if stage == "matched" else None,
                True,
            )
        c = block["compare"]
        for key in (
            "play",
            "first",
            "strict",
            "visits",
            "values",
            "same_tied",
            "tied_change",
        ):
            count(c[key], 0, TEST)
        count(c["tied_change"], 0, min(c["same_tied"], c["play"]))
        count(
            c["same_tied"],
            0,
            min(TEST - c["values"], block["stable"]["ties"], block["shuffle"]["ties"]),
        )
        count(c["first"], 0, c["values"])
        count(
            c["strict"],
            0,
            min(
                c["first"],
                TEST - max(block["stable"]["ties"], block["shuffle"]["ties"]),
            ),
        )
        gap = number(c["gap"])
        require(gap >= 0 and (gap > 0) == bool(c["values"]), "Q change")
        count(block["fewer"], 0, TEST)
        count(block["more"], 0, TEST - block["fewer"])
    full, matched = fixed["full"], fixed["matched"]
    require(matched["fewer"] == matched["more"] == 0, "matched rows")
    cost = matched["stable"]["work"]["transitions"]
    require(cost == matched["shuffle"]["work"]["transitions"], "different predictions")
    for order, changed, key in zip(
        ORDERS, fixed["changes"], ("fewer", "more"), strict=True
    ):
        before, after = full[order.lower()], matched[order.lower()]
        count(after["limited"], full[key], full[key])
        count(changed, 0, full[key])
        count(before["work"]["transitions"] - cost, full[key], 128 * full[key])


def validate(task, block):
    count(block["diagnostic"], TEST, TEST)
    validate_fixed(task, block["fixed"])
    arms = dict(zip(NAMES, block["arms"], strict=True))
    for name, row in arms.items():
        kind, order = name.split()
        budget, cap = DEPLOY[kind]
        count(row["budget"], budget, budget)
        require(row["shuffle"] is (order == "Shuffle"), "wrong policy order")
        if cap is None:
            require(row["cap"] is None, "unexpected ceiling")
        else:
            count(row["cap"], cap, cap)
        n = score(task, row["score"])
        accounting(task, row["audit"], n, budget, cap)
    block["arms"] = arms


def read(raw=None):
    return panel(STUDY, 41_000_000, validate, raw)


def contrast(name, blocks, plus, minus):
    def difference(arms, i):
        return sum(rewards(arms[k])[i] for k in plus) - sum(
            rewards(arms[k])[i] for k in minus
        )

    rows = [[difference(b["arms"], i) for i in range(STARTS)] for b in blocks]
    means = [fmean(r) for r in rows]
    values = [v for row in rows for v in row]
    return [
        name,
        estimate(means),
        sum(v > 0 for v in means),
        sum(v > 0 for v in values),
        values.count(0),
        sum(v < 0 for v in values),
        f"{min(values):.2f}",
    ]


def changes(data):
    for task, blocks in data.items():
        for kind in DEPLOY:
            yield contrast(
                f"{task} {kind} Shuffle − Stable",
                blocks,
                [f"{kind} Shuffle"],
                [f"{kind} Stable"],
            )
        for order in ORDERS:
            for kind in ("Capped", "Long"):
                yield contrast(
                    f"{task} {order} {kind} − Short",
                    blocks,
                    [f"{kind} {order}"],
                    [f"Short {order}"],
                )
        yield contrast(
            f"{task} Interaction",
            blocks,
            ["Long Shuffle", "Short Stable"],
            ["Long Stable", "Short Shuffle"],
        )


def cost(task, name, blocks):
    rows = [b["arms"][name] for b in blocks]
    data = [r["audit"] for r in rows]
    n = sum(a["work"]["roots"] for a in data)
    calls = sum(a["work"]["transitions"] for a in data)
    visits = sum(a["visits"] for a in data)
    balance = [
        sum(a[k] for a in data)
        for k in (
            "limited",
            "asymmetric",
            "interrupted_asymmetric",
            "ties",
            "interrupted_ties",
        )
    ]
    return [
        f"{task} {name}",
        f"{fmean(fmean(rewards(r)) for r in rows):.2f}",
        n,
        visits,
        calls,
        f"{visits / n:.2f}",
        f"{calls / n:.2f}",
        *balance,
    ]


def diagnostic(task, blocks, stage):
    rows = [b["fixed"][stage] for b in blocks]

    def both(field):
        def get(row):
            return row["work"]["transitions"] if field == "cost" else row[field]

        return " / ".join(
            str(sum(get(r[k]) for r in rows)) for k in ("stable", "shuffle")
        )

    return [
        f"{task} {stage.title()}",
        both("cost"),
        both("visits"),
        both("limited"),
        both("asymmetric"),
        both("ties"),
        sum(r["fewer"] for r in rows),
        sum(r["more"] for r in rows),
        *(
            sum(r["compare"][k] for r in rows)
            for k in ("visits", "values", "strict", "play", "tied_change")
        ),
        " / ".join(str(sum(r["fixed"]["changes"][i] for r in blocks)) for i in (0, 1))
        if stage == "matched"
        else "--",
    ]


def tables(data):
    yield table(
        [
            "Task and Policy",
            "Return",
            "Steps",
            "Visits",
            "Transitions",
            "Visits per Step",
            "Predictions per Step",
            "Stopped",
            "Uneven",
            "Both",
            "Q Ties",
            "Stopped Ties",
        ],
        [cost(t, name, blocks) for t, blocks in data.items() for name in NAMES],
    )
    yield table(
        [
            "Contrast",
            "Mean ± SE",
            "Positive Blocks",
            "Better",
            "Same",
            "Worse",
            "Worst",
        ],
        changes(data),
    )
    yield table(
        [
            "Task and Stage",
            "Predictions",
            "Visits",
            "Stopped",
            "Uneven",
            "Ties",
            "Fewer",
            "More",
            "Visit Changes",
            "Q Changes",
            "Strict",
            "Play",
            "Same Q Tie",
            "Cap Flips",
        ],
        [
            diagnostic(t, blocks, stage)
            for t, blocks in data.items()
            for stage in ("full", "matched")
        ],
    )


def write_rows(data, out):
    out.writerow(["task", "seed", "start", *NAMES])
    for task, blocks in data.items():
        for row in blocks:
            for i in range(STARTS):
                out.writerow(
                    [task, row["seed"], i, *(rewards(row["arms"][k])[i] for k in NAMES)]
                )


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
