"""Check menu order, tie choices, and paired control returns."""

from collections import Counter

from evidence import (
    BATCH,
    HERE,
    STARTS,
    TASKS,
    TEST,
    count,
    number,
    objects,
    panel,
    require,
    run,
    score,
    table,
    work,
)
from frontier import BUDGETS, levels, pairs, starts
from horizon import effect

STUDY = HERE / "order"
FIXED = ("Base", "Root", "Inside", "Both", "Mirror")
RECOMMEND = (*FIXED[:-1], "Shuffle")
RAW = ("First", "Last", "Random")
SHIFT = ("ShiftFirst", "ShiftLast", "ShiftKeep", "ShiftRandom")
ARMS = (*RECOMMEND, *RAW, *SHIFT, "ShuffleShift")
ENDS = ("rail", "tilt", "both", "unknown", "limit")


def calls(task, row, n, batches, budget):
    w = row["work"]
    work(w, n, budget)
    count(w["initial_batches"], batches, batches)
    count(w["transitions"], TASKS[task] * n, budget * n)
    count(w["recurrent_batches"], TASKS[task] * batches, budget * batches)


def diagnostic(task, fixed, budget):
    base = fixed["Base"]["compare"]["same_tied"]
    count(base, 0, TEST)
    for k, row in fixed.items():
        calls(task, row, TEST, TEST // BATCH, budget)
        a = row["compare"]
        play, first, strict = a["play"], a["first"], a["strict"]
        same, changed = a["same_tied"], a["tied_change"]
        values, visits = a["values"], a["visits"]
        cap = 0 if k == "Base" else TEST
        count(play, 0, cap)
        count(values, 0, cap)
        count(visits, 0, 0 if task == "Cart" else cap)
        count(first, 0, values)
        count(strict, 0, min(first, TEST - base))
        count(same, max(0, base - values), min(base, TEST - values))
        count(changed, max(0, play + same - TEST), min(same, play))
        gap = number(a["gap"])
        require(gap >= 0 and (gap > 0) == (values > 0), "maximum Q difference")
        if task == "Cart":
            # Equal visits give priority to Q and then to menu order.
            require(strict <= play - changed <= values, "two-action reversals")
            if k in ("Root", "Both"):
                require(changed == same, "reversed tie")
            else:
                require(changed == 0 and play == first, "aligned tie")


def overlap(n, x, y, both):
    count(both, max(0, x + y - n), min(x, y))


def audit(task, k, a, n):
    require(0 <= number(a["residual"]) <= 1e-9, "score reconstruction")
    raw, shift = a["raw_tie"], a["shift_tie"]
    no = a["no_penalty"]
    moved, tied = a["shift_changes"], a["tied_changes"]
    played, on_ties = a["overrides"], a["tied_overrides"]
    for x in (raw, shift, no, moved, played):
        count(x, 0, n)
    overlap(n, no, shift, a["no_penalty_ties"])
    overlap(n, moved, shift, tied)
    overlap(n, played, shift, on_ties)

    # Index the change of first maximum by the raw and new tie flags.
    ss, st, ts, tt = a["changes"]
    for x in (ss, st, ts, tt):
        count(x, 0, n)
    count(ss + st, 0, n - raw)
    count(ts + tt, 0, raw)
    count(ss + ts, 0, n - shift)
    count(st + tt, 0, shift)
    if k in RECOMMEND:
        require(played == 0, "changed recommendation")
    elif k in RAW:
        if k == "First":
            # Within either group, two discrepancies bound the third.
            for x, y, z in [
                (played - on_ties, moved - tied, ss + ts),
                (on_ties, tied, st + tt),
            ]:
                require(abs(x - y) <= z <= x + y, "inconsistent maxima")
    else:
        require(played - on_ties == moved - tied, "unique shifted winner")
        if k == "ShiftFirst":
            require(on_ties == tied, "shifted first")
        if k == "ShiftKeep":
            require(on_ties <= tied, "discarded a maximizing recommendation")
    if task == "Cart":
        # With two actions a tie includes every action.
        require(tt == 0, "two tied scores changed first maximum")
        if k in ("Root", "Both"):
            require(moved == ss + st + raw - ts, "reversed menu")
        elif k not in ("Shuffle", "ShuffleShift"):
            require((moved, tied) == (ss + st + ts, st), "ordered menu")
        if k in RAW:
            count(played, raw if k == "Last" else 0, 0 if k == "First" else raw)
        if k == "ShiftKeep":
            require(on_ties == 0, "changed a two-way tie")
        if k == "ShiftLast":
            require(on_ties == shift - tied, "shifted last")


def deployment(task, arms, budget):
    for k, row in arms.items():
        summary = row["score"]
        n = score(task, summary)
        calls(task, row, n, max(summary["steps"]), budget)
        audit(task, k, row["audit"], n)
        end = row["end"]
        require(end.count("limit") == summary["limits"], "limit count")
        for why, length in zip(end, summary["steps"], strict=True):
            require(why in ENDS, "unknown boundary code")
            if why == "limit":
                require(length == (500 if task == "Cart" else 200), "early limit")

    def same(k, other):
        for field in ("score", "end", "audit", "work"):
            require(arms[k][field] == arms[other][field], (k, other, field))

    # Induction on the paired episodes. No changed choices means no new states.
    for k in (*RAW, *SHIFT, "ShuffleShift"):
        if arms[k]["audit"]["overrides"] == 0:
            same(k, "Shuffle" if k == "ShuffleShift" else "Base")
    for group, key in [(RAW, "raw_tie"), (SHIFT, "shift_tie")]:
        if arms[group[0]]["audit"][key] == 0:
            for k in group[1:]:
                same(k, group[0])
    if arms["ShiftFirst"]["audit"]["tied_changes"] == 0:
        same("ShiftFirst", "ShiftKeep")


def validate(task, block):
    count(block["calibration"], 1024, 1024)
    count(block["diagnostic"], TEST, TEST)
    mean = number(block["mean"])
    require(mean == 1 if task == "Cart" else mean < 0, "calibration")
    budgets = objects(block["budgets"], "budget", BUDGETS)
    block["fixed"] = {}
    for b, entry in budgets.items():
        count(b, 32, 128)
        fixed = objects(entry["fixed"], "arm", FIXED)
        arms = objects(entry["arms"], "arm", ARMS)
        diagnostic(task, fixed, b)
        deployment(task, arms, b)
        block["fixed"][b] = fixed
        budgets[b] = arms
    block["budgets"] = budgets


def read(raw=None):
    return panel(STUDY, 40_000_000, validate, raw)


def combine(a, b, fn):
    return [
        [fn(x, y) for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def matched(g, b):
    return combine(
        pairs(g, b, "Base", "Root"),
        pairs(g, b, "Both", "Inside"),
        lambda x, y: (x + y) / 2,
    )


def comparisons(data):
    for t, g in data.items():
        for name, groups in [
            ("Matched vs Mismatched", [matched(g, b) for b in BUDGETS]),
            (
                "ShiftKeep vs ShiftFirst",
                [pairs(g, b, "ShiftKeep", "ShiftFirst") for b in BUDGETS],
            ),
        ]:
            lo, hi = groups
            change = combine(hi, lo, lambda x, y: x - y)
            for label, delta in zip(
                (*BUDGETS, "128 vs 32"), (lo, hi, change), strict=True
            ):
                yield [t, name, label, *effect(delta)]


def fixed_row(t, g, b, k):
    rows = [r["fixed"][b][k] for r in g]
    return [
        f"{t} {b} {k}",
        sum(r["work"]["roots"] for r in rows),
        sum(r["work"]["transitions"] for r in rows),
        *(
            sum(r["compare"][key] for r in rows)
            for key in (
                "same_tied",
                "tied_change",
                "play",
                "first",
                "strict",
                "visits",
                "values",
            )
        ),
        f"{max(r['compare']['gap'] for r in rows):.3g}",
    ]


def costs(t, g, b, k):
    rows = [r["budgets"][b][k] for r in g]
    n = sum(r["work"]["roots"] for r in rows)
    paid = sum(r["work"]["transitions"] for r in rows)
    a = [r["audit"] for r in rows]

    def total(key):
        return sum(r[key] for r in a)

    return [
        f"{t} {b} {k}",
        n,
        paid,
        f"{paid / n:.2f}",
        total("raw_tie"),
        total("shift_tie"),
        " / ".join(str(sum(x)) for x in zip(*(r["changes"] for r in a), strict=True)),
        *(
            f"{total(x)} / {total(y)}"
            for x, y in [
                ("shift_changes", "tied_changes"),
                ("overrides", "tied_overrides"),
                ("no_penalty", "no_penalty_ties"),
            ]
        ),
        f"{max(r['residual'] for r in a):.3g}",
    ]


def endings(g):
    for b in BUDGETS:
        for k in ARMS:
            end = Counter(e for r in g for e in r["budgets"][b][k]["end"])
            yield [f"{b} {k}", *(end[x] for x in ENDS)]


def tables(data):
    yield table(
        ["Task", "Comparison", "Visits", "Effect", "Blocks", "Starts", "Worst"],
        comparisons(data),
    )
    for t, g in data.items():
        yield table(
            [
                "Task and Policy",
                "32",
                "128",
                "128 vs 32",
                "Blocks",
                "Starts",
                "Worst",
                "Effect vs Base at 32",
                "Effect vs Base at 128",
            ],
            [levels(t, g, k) for k in ARMS],
        )
    for t, g in data.items():
        yield table(
            [
                "Task, Visits, and Menu",
                "Roots",
                "Transitions",
                "Same Q Ties",
                "Changed on These",
                "Play",
                "First",
                "Strict",
                "Visit Changes",
                "Q Changes",
                "Maximum Gap",
            ],
            [fixed_row(t, g, b, k) for b in BUDGETS for k in FIXED],
        )
    for t, g in data.items():
        yield table(
            [
                "Task, Visits, and Policy",
                "Decisions",
                "Transitions",
                "Per Decision",
                "Raw Ties",
                "New Ties",
                "SS / ST / TS / TT",
                "ShiftFirst vs Play",
                "Overrides",
                "No Penalty",
                "Maximum Error",
            ],
            [costs(t, g, b, k) for b in BUDGETS for k in ARMS],
        )
    yield table(
        ["Visits and Policy", *(x.title() for x in ENDS)], endings(data["Cart"])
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
