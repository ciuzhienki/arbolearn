"""Audit priority orders of two frozen skills without the Rust evaluator."""

import argparse
import csv
import math
from pathlib import Path

from bench.compare.options.selection import report
from bench.compare.options.selection.report import GAMMA, LIMIT, SHAPES, require
from bench.compare.options.selection.work import CAPS, compare_prefix

PARTS = {"smoke": range(999, 1000), "first": range(1001, 1065)}
PARTS["second"] = range(1065, 1129)
ARMS = ("d", "c", "f", "h")
ORDERS = ("ok", "ko")
METRICS = ("n", "work", "decisions", "o", "k")
EXTRAS = ("work", "decisions", "used", "starts")
COVERAGE = ["o_only", "k_only", "both", "conflict"]
FIT = ["steps", "rows", "o", "k", "u_j", "o_j", "k_j", "ok_j", "ko_j", *COVERAGE]
FIELDS = ["task", "block", *FIT, "cap"]
FIELDS += [f"{a}_{m}" for a in "dcf" for m in (*METRICS, "pick")]
FIELDS += ["h_" + m for m in (*METRICS, *ORDERS, "pick")]
FIELDS += [f"h_{a}_{m}" for a in ORDERS for m in EXTRAS]


def near(a, b):
    return math.isfinite(a) and abs(a - b) < 1e-9


def self_check():
    """Repeat the ownership and priority examples from tests.rs."""
    good, bad = "44540g", "41xxxg"
    cases = {("x5540g", "40gxxx"): GAMMA**4, (good, bad): GAMMA**4, (bad, good): 0.0}
    for libraries, expected in cases.items():
        require(near(report.value("key-visible", *libraries), expected), "active skill")


def exact(row):
    task, o, k = row["task"], row["o"], row["k"]
    empty = "x" * SHAPES[task]
    error = 0.0
    policies = {"u": (empty,), "o": (o,), "k": (k,), "ok": (o, k), "ko": (k, o)}
    for name, libraries in policies.items():
        score = report.value(task, *libraries)
        actual = float(row[name + "_j"])
        require(near(actual, score), f"{name} exact return")
        error = max(error, abs(actual - score))
    pairs = [report.commands(task, s, (o, k)) for s in range(SHAPES[task])]
    starts = [(a in "4567") + 2 * (b in "4567") for a, b in pairs]
    seen = [starts.count(i) for i in (1, 2, 3)]
    seen.append(sum(i == 3 and a != b for i, (a, b) in zip(starts, pairs, strict=True)))
    require([int(row[c]) for c in COVERAGE] == seen, "start coverage")
    live = [a for a in "ok" if row[a] != empty]
    require(len(live) < 2 or o != k, "duplicate skill")
    for a in live:
        require("g" in row[a] and set(row[a]) & set("4567"), "invalid skill")
    return live, error


def check(row):
    live, error = exact(row)
    width, cap, steps = len(live), int(row["cap"]), int(row["steps"])
    require(16 <= steps <= 16 * LIMIT, "teacher steps")
    require(0 < int(row["rows"]) <= 16 * steps, "teacher rows")
    rollouts = [(0,) * 4, (2,) * 4, (4, 3, 3, 5)][width]
    cost = {a: [int(row[f"{a}_{m}"]) for m in METRICS[:3]] for a in ARMS}
    for (arm, (n, work, decisions)), count in zip(cost.items(), rollouts, strict=True):
        bound = min(cap, n * count * LIMIT)
        require(n * count <= decisions <= work <= bound, f"{arm} cost")
        require(n > 0 if count else n == 0, f"{arm} rounds")
        if count and arm != "f":
            require(cap - work < count * LIMIT, f"{arm} left an affordable round")
        names = ("o", "k", *ORDERS) if arm == "h" else ("o", "k")
        scores = {"u": 0.0} | {a: float(row[f"{arm}_{a}"]) for a in names}
        legal = {"u", *live, *(ORDERS if width == 2 else ())}
        for a, score in scores.items():
            require(math.isfinite(score), f"{arm} score")
            require(a in legal or score == 0, f"{arm} scored an absent choice")
        # Dictionary order matches the Rust slots, so ties keep the first choice.
        require(row[arm + "_pick"] == max(scores, key=scores.get), f"{arm} winner")
    extra = {a: [int(row[f"h_{a}_{m}"]) for m in EXTRAS] for a in ORDERS}
    paid = cost["h"][0] if width == 2 else 0
    for a, other in (("ok", "k_only"), ("ko", "o_only")):
        work, decisions, used, starts = extra[a]
        require(paid <= decisions <= work <= paid * LIMIT, f"{a} cost")
        require(0 <= used <= paid and used <= starts <= decisions, f"{a} starts")
        require((used == 0) == (starts == 0), f"{a} use count")
        require(int(row[other]) > 0 or starts == 0, f"{a} impossible start")
        if paid and not starts:
            require(row["h_" + a] == row["h_" + a[0]], f"{a} unused backup")
    require(cost["f"][0] == cost["h"][0], "control rounds")
    for i in (1, 2):
        total = cost["f"][i] + sum(extra[a][i - 1] for a in ORDERS)
        require(cost["h"][i] == total, "order cost omitted")
    require(all(row["f_" + a] == row["h_" + a] for a in "ok"), "control scores")
    compare_prefix(row, "f", row, "c")
    if width < 2:
        for a in "cfh":
            same = all(row[f"d_{m}"] == row[f"{a}_{m}"] for m in (*METRICS, "pick"))
            require(same, "arms differ without two skills")
    return width, sum(extra[a][3] for a in ORDERS), error


def growth(low, high):
    require(all(low[f] == high[f] for f in FIT), "fit changed between caps")
    for arm in ARMS:
        compare_prefix(low, arm, high, arm)
    rounds = int(high["h_n"]) - int(low["h_n"])
    if not int(low["h_ok_work"]):
        return
    for a in ORDERS:
        fields = [f"h_{a}_{m}" for m in EXTRAS]
        work, decisions, used, starts = (int(high[f]) - int(low[f]) for f in fields)
        require(rounds <= decisions <= work <= rounds * LIMIT, f"{a} prefix cost")
        require(
            0 <= used <= rounds and used <= starts <= decisions, f"{a} prefix starts"
        )
        require(bool(used) == bool(starts), f"{a} prefix use count")
        require(rounds or low["h_" + a] == high["h_" + a], f"{a} prefix score")


def audit(rows, blocks):
    keys = {(r["task"], int(r["block"]), int(r["cap"])): r for r in rows}
    require(len(keys) == len(rows), "duplicate case")
    expected = {(t, b, c) for t in SHAPES for b in blocks for c in CAPS}
    require(set(keys) == expected, "missing or unexpected case")
    results = []
    for key, row in keys.items():
        try:
            require(None not in row and None not in row.values(), "column count")
            results.append(check(row))
            if key[2] == CAPS[0]:
                growth(row, keys[*key[:2], CAPS[1]])
        except (TypeError, ValueError) as ex:
            raise ValueError(f"{key}: {ex}") from ex
    widths, starts, errors = zip(*results, strict=True)
    return widths.count(2), sum(starts), max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    self_check()
    for part in ("smoke",) if args.smoke else ("first", "second"):
        with (args.root / (part + ".csv")).open(newline="") as src:
            reader = csv.DictReader(src)
            require(reader.fieldnames == FIELDS, "unexpected columns")
            pairs, starts, error = audit(list(reader), PARTS[part])
        print(part, f"{pairs} two-skill rows, {starts} backup starts, err {error:.3g}")


if __name__ == "__main__":
    main()
