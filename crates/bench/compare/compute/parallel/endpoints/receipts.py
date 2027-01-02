"""Validate every pass, including setup, warmup, and the slowest jobs."""

import math

from experiment import check

MODES = (
    "Teacher",
    "Literal",
    "Dense",
    "Direct",
    "Raw",
    "Linear",
    "Previous",
    "Growing",
    "Full",
    "Cache",
    "Lazy",
)
ENDPOINT = {"Teacher", "Direct", "Previous"}
LITERAL = {"Growing", "Literal", "Linear", "Raw"}
DENSE = {"Full", "Dense", "Cache"}
PLANNER = {"Teacher", "Growing", "Literal", "Dense"}


def row(items):
    check(len(items) == 17, "wrong width")
    result = dict(
        zip(
            (
                "pair",
                "reverse",
                "position",
                "mode",
                "seed",
                "n",
                "initial",
                "batches",
                "rows",
                "tickets",
                "longest",
                "digest",
                "chosen",
                "loss",
                "worst",
                "setup",
                "time",
            ),
            items,
            strict=True,
        )
    )
    for key, value in result.items():
        if key in ("chosen", "loss", "worst"):
            result[key] = float(value)
            check(math.isfinite(result[key]), "nonfinite summary")
        elif key not in ("mode", "digest"):
            result[key] = int(value)
            check(result[key] >= 0, "negative count")
    digest = result["digest"]
    check(
        len(digest) == 16 and set(digest) <= set("0123456789abcdef"), "invalid digest"
    )
    return result


def compare(a, b, names):
    for name in names:
        check(a[name] == b[name], f"inconsistent {name}")


def read(job, args):
    _, count, repeats, warm, seed = args
    total = count * repeats
    slots = job["slots"]
    check(
        count - 1e-8 <= job["minimum"] <= slots + 1e-8 and slots >= count, "query bound"
    )
    check(
        job["prepare"] > 0 and 0 <= job["tv"] <= 1 and 0 <= job["gap"] <= 2, "metadata"
    )
    check(len(job["rows"]) == 4 * len(MODES), "missing pass")
    actual = {}
    orders = {}
    for j, items in enumerate(job["rows"]):
        y = row(items)
        pair, pos = divmod(j, len(MODES))
        phase, reverse = divmod(pair, 2)
        k = phase, reverse
        kind = y["mode"]
        check((y["pair"], y["reverse"], y["position"]) == (*k, pos), "pass order")
        check(y["seed"] == (seed if phase else warm) and y["n"] == total, "tape")
        check(kind in MODES and kind not in actual.setdefault(k, {}), "duplicate arm")
        actual[k][kind] = y
        orders.setdefault(k, []).append(kind)
        check(abs(y["chosen"]) <= total, "chosen sum")
        check(y["time"] > 0 and (y["setup"] > 0) == (kind == "Cache"), "clock")
        check(0 <= y["worst"] <= 2.0 + 1e-11 and y["loss"] >= 0, "payoff error")
        worst = y["worst"] ** 2
        check(worst - 1e-12 <= y["loss"] <= total * worst + 1e-10, "squared error")
        check(y["initial"] == (total if kind in PLANNER else 0), "initial rows")
        units = y["rows"]
        if kind == "Cache":
            check(units == y["batches"] == 0, "cache hit")
        else:
            check(total <= units <= slots * repeats, "successor rows")
            expected = units if kind == "Lazy" else total
            check(y["batches"] == expected, "successor batches")
        if kind in ENDPOINT | LITERAL:
            check(
                total * 4 <= y["tickets"]
                and units <= y["tickets"] <= total * y["longest"],
                "list length",
            )
            if kind in ENDPOINT:
                check(y["tickets"] <= 8 * units, "endpoint cap")
        else:
            check(y["tickets"] == y["longest"] == 0, "unexpected tickets")
        if kind in DENSE:
            check(y["loss"] == y["worst"] == 0, "dense payoff")
            if kind != "Cache":
                check(units == slots * repeats, "missing dense scores")
    equal = ("digest", "chosen", "loss", "worst")
    for y in actual.values():
        for family in (ENDPOINT, LITERAL):
            for name in family:
                compare(
                    y[name], y[min(family)], ("rows", "tickets", "longest", "chosen")
                )
        for a, b in (
            ("Teacher", "Direct"),
            ("Literal", "Raw"),
            ("Growing", "Linear"),
            ("Full", "Dense"),
            ("Full", "Cache"),
        ):
            compare(y[a], y[b], equal)
    for phase in (0, 1):
        check(orders[phase, 0] == orders[phase, 1][::-1], "unpaired order")
        for mode in MODES:
            compare(
                actual[phase, 0][mode],
                actual[phase, 1][mode],
                (*equal, "rows", "batches", "initial", "tickets", "longest"),
            )
    return actual


def validate(jobs, expected):
    blocks = {}
    check(len(jobs) == len(expected), "missing jobs")
    for entry, job in zip(expected, jobs, strict=True):
        panel, block, arm, args = entry
        check(job["job"] == [panel, block, arm, list(args)], "schedule")
        blocks[panel, block, arm] = read(job, args)
    check(len(blocks) == len(jobs), "duplicate input")
    for (panel, block, arm), online in blocks.items():
        if arm != "online":
            continue
        lookup = blocks[panel, block, "lookup"]
        loose = blocks[panel, block, "loose"]
        for pair, results in online.items():
            for name, result in results.items():
                compare(
                    result,
                    lookup[pair][name],
                    ("digest", "chosen", "loss", "worst", "rows", "tickets", "longest"),
                )
            # Same support but no exact score equality test is possible for
            # Loose here. It uses a different stream and a subset of the roots.
            check(len(loose[pair]) == len(results), "missing stress control")
    return blocks


def compare_replay(old, new):
    check(len(old) == len(new), "missing replay")
    for a, b in zip(old, new, strict=True):
        compare(a, b, ("job", "slots", "minimum", "tv", "gap"))
        for x, y in zip(a["rows"], b["rows"], strict=True):
            check(x[:-2] == y[:-2], f"replay mismatch {a['job']} {x[:4]}")


def measured(block):
    result = {}
    for mode in MODES:
        x = block[1, 0][mode].copy()
        for key in ("time", "setup"):
            x[key] += block[1, 1][mode][key]
        result[mode] = x
    return result
