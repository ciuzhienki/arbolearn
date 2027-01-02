"""Check costs and exact policy quality of a fixed validation replay."""

import argparse
import csv
import io
import math
from collections import defaultdict
from functools import cache
from pathlib import Path

from bench.compare.options.selection.report import (
    LIMIT,
    SHAPES,
    outcomes,
    require,
    value,
)

TASKS = [t for t in SHAPES if t not in ("dry-standard", "key-visible")]
PARTS = {"smoke": range(799, 800), "first": range(801, 833), "second": range(833, 865)}
ARMS = ("full", "skip", "pair", "early", "known", "cert", "reverse")
COST = [a + "_" + suffix for a in ARMS for suffix in ("calls", "work")]
COUNTS = ["absent", "late", "baseline", *COST]


@cache
def absent(task, labels):
    """Expected skipped calls and steps per pair before seeing validation draws."""
    # Every live state in these tasks offers all primitive actions.
    n = 2 if SHAPES[task] == 6 else 4
    mass = {36 if task.endswith("cliff") else 0: 1.0}
    calls = work = 0.0
    for i in range(1, LIMIT + 1):
        future = defaultdict(float)
        for s, w in mass.items():
            key = 2 if task == "key-hidden" and s == 4 else s
            if labels[key] in "4567":
                continue
            for a in range(n):
                for p, t, _, done in outcomes(task, s, a):
                    share = w * p / n
                    if done or i == LIMIT:
                        calls += share
                        work += i * share
                    else:
                        future[t] += share
        mass = future
    return calls, work


def check(row):
    task = row["task"]
    labels = {"u": "x" * SHAPES[task], "o": row["o"], "k": row["k"]}
    live = [a for a in "ok" if labels[a] != labels["u"]]
    require(len({labels[a] for a in live}) == len(live), "duplicate proposal")
    require(
        all("g" in labels[a] and set(labels[a]).intersection("4567") for a in live),
        "invalid proposal",
    )
    gains = {"u": 0.0, **{a: float(row[a + "_mean"]) for a in "ok"}}
    require(
        all(math.isfinite(x) and (x == 0 or a in live) for a, x in gains.items()),
        "invalid gain",
    )
    require(row["pick"] == max(gains, key=gains.get), "incorrect tie order")
    scores = {a: float(row[a + "_j"]) for a in labels}
    errors = [abs(scores[a] - value(task, label)) for a, label in labels.items()]
    require(all(e < 1e-9 for e in errors), "invalid return")
    c = {k: int(row[k]) for k in COUNTS}
    require(all(x >= 0 for x in c.values()), "negative count")
    n = 256 if live else 0
    require(c["full_calls"] == 2 * n and c["absent"] + c["late"] <= n, "invalid visits")
    require(c["skip_calls"] == 2 * n - c["absent"], "wrong number of known zeros")
    require(n <= c["baseline"] <= LIMIT * n, "invalid fallback charge")
    for arm in ARMS:
        calls = c[arm + "_calls"]
        work = c[arm + "_work"]
        require(calls <= 2 * n and work <= c["full_work"], "budget")
        if arm not in ("pair", "early"):
            calls -= n
            work -= c["baseline"]
        require(0 <= calls <= work <= LIMIT * calls, "invalid charged work")
        if arm in ("cert", "reverse"):
            require(
                c[arm + "_calls"] <= c["skip_calls"]
                and c[arm + "_work"] <= c["skip_work"],
                "evaluated known zeros",
            )
    require(c["pair_calls"] % 2 == 0, "unpaired evaluation")
    for a, b in (("full", "skip"), ("pair", "early")):
        omitted = c[a + "_calls"] - c[b + "_calls"]
        saved = c[a + "_work"] - c[b + "_work"]
        require(
            0 <= omitted <= c["absent"] and omitted <= saved <= LIMIT * omitted,
            "incorrect omitted work",
        )
    delta = scores[row["pick"]] - scores["u"]
    tol = 1e-10 * (1 + abs(scores["u"]))
    for a in live:
        # These expectations are independent checks, not inputs to the Rust decision.
        calls, steps = absent(task, labels[a])
        row["expected_calls"] = row.get("expected_calls", 0.0) + calls * n / len(live)
        row["expected_steps"] = row.get("expected_steps", 0.0) + steps * n / len(live)
    row.update(
        c,
        starts=n,
        split=int(len(live) == 2),
        cert_extra=int(c["cert_work"] > c["early_work"]),
        wins=int(delta > tol),
        losses=int(delta < -tol),
    )
    return max(errors)


def read(root, part):
    with (root / (part + ".csv")).open() as src:
        rows = list(csv.DictReader(src))
    keys = {(r["task"], int(r["block"])) for r in rows}
    require(
        keys == {(t, b) for t in TASKS for b in PARTS[part]} and len(keys) == len(rows),
        "incomplete grid",
    )
    error = max(check(row) for row in rows)
    print(part, len(rows), "fits, max absolute return difference", error)
    return rows


def totals(part, task, rows):
    line = {"part": part, "task": task, "fits": len(rows)}
    for field in ("starts", "split", *COUNTS, "cert_extra", "wins", "losses"):
        line[field] = sum(row[field] for row in rows)
    for field in ("expected_calls", "expected_steps"):
        line[field] = round(math.fsum(r.get(field, 0.0) for r in rows), 3)
    if task != "all":
        line["j"] = math.fsum(float(row[row["pick"] + "_j"]) for row in rows) / len(
            rows
        )
    else:
        line["j"] = ""
    return line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        read(args.root, "smoke")
        return
    panels = {k: read(args.root, k) for k in ("first", "second")}
    panels["both"] = panels["first"] + panels["second"]
    results = []
    for part, rows in panels.items():
        for task in [*TASKS, "all"]:
            group = rows if task == "all" else [r for r in rows if r["task"] == task]
            results.append(totals(part, task, group))
    target = args.root / "summary.csv"
    out = io.StringIO()
    writer = csv.DictWriter(out, list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    if args.write:
        target.write_text(out.getvalue())
    else:
        require(target.read_text() == out.getvalue(), "summary mismatch")
    for line in results:
        if line["task"] == "all" or line["part"] == "both":
            full = line["full_work"]
            saved = (
                [f"{a} {100 * (1 - line[a + '_work'] / full):.2f}%" for a in ARMS[1:]]
                if full
                else ["empty"]
            )
            print(line["part"], line["task"], full, *saved)


if __name__ == "__main__":
    main()
