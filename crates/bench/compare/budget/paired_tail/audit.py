"""Audit the paired-tail probe and pair all endpoints by task, panel and fit."""

import argparse
import csv
import hashlib
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from action_cross import EPS, FITS, TASKS, require
from exit import SCORES, changes
from slot_cross import check_moves, count

PANELS = (9730, 9731)
N, LIMIT, H = 16, 2560, 512
IDS = {"Lake": 1, "Cliff": 2, "Contracts": 3}
FIELDS = [
    "panel",
    "task",
    "seed",
    "key",
    "trust",
    "draws",
    "slots",
    "roots",
    "rows8",
    "rows128",
    "changes",
    "calls",
    "shared",
    "checks",
    "enclosed",
    "backed",
    "low",
    "point",
    "high",
    "two",
    "two_calls",
    "two_shared",
    "full",
    "full_calls",
    "full_shared",
    "j8",
    "j128",
    "short",
    "long",
]
ARMS = ("short", "long", "point", "two", "full", "bounded")
NUMBERS = {"trust", "low", "point", "high", "two", "full", "j8", "j128"}


def value(k, x):
    if k in ("task", "short", "long"):
        return x
    if k in NUMBERS:
        z = float(x)
        require(math.isfinite(z), f"nonfinite {k}")
        return z
    return count(x)


def check(r, seen):
    require(r.panel in PANELS and r.task in TASKS, "wrong panel")
    require(0 <= r.seed - 1000 * r.panel < FITS, "wrong seed")
    key = 0xF171_0000_0000_0000 | (IDS[r.task] << 40) | (r.seed << 8)
    require(r.key == key, "wrong validation stream")
    states, width, draws, trust = TASKS[r.task]
    require(r.roots == len(states) and r.draws == 2 * draws, "bad observations")
    require(
        abs(r.trust - trust) < EPS and seen.setdefault(r.task, r.trust) == r.trust,
        "changed pilot",
    )
    require(
        4 * r.roots <= r.rows8 <= 8 * r.roots
        and width * r.roots <= r.rows128 <= 128 * r.roots,
        "bad recurrent rows",
    )
    require(r.slots <= 3 * r.roots * width and r.slots != 1, "bad slot count")
    low, high = SCORES[r.task]
    for moves, j in [(r.short, r.j8), (r.long, r.j128)]:
        check_moves(moves, r.task)
        require(low - EPS <= j <= high + EPS, "task score")
        k = (r.task, r.seed if r.task == "Contracts" else None, moves)
        require(seen.setdefault(k, j) == j, "same policy with different scores")
    require(r.changes == changes(r.short, r.long), "action disagreement count")
    if r.task == "Contracts":
        require(r.slots == 0 and (r.rows8, r.rows128) == (8, 128), "contract work")
    if not r.changes:
        require(
            all(getattr(r, k) == 0 for k in FIELDS[11:25]), "charged identical policies"
        )
        return
    require(1 <= r.checks <= 11, "check count")
    require(N <= r.calls <= LIMIT and r.calls <= r.full_calls, "hard cap")
    require(r.shared <= r.calls and r.shared <= r.full_shared, "shared prefix")
    require(
        r.calls + r.shared <= r.backed <= r.checks * (r.calls + r.shared), "backup work"
    )
    require(r.enclosed <= r.backed, "interval work")
    for n, calls, shared in [
        (N, r.full_calls, r.full_shared),
        (2, r.two_calls, r.two_shared),
    ]:
        require(
            n <= calls and shared <= calls and calls + shared <= n * 2 * H, "full work"
        )
    require(
        r.two_calls <= min(LIMIT, r.full_calls) and r.two_shared <= r.full_shared,
        "two work",
    )
    if r.task == "Contracts":
        require(
            (r.full_calls, r.two_calls) == (N * 2 * H, 4 * H) and r.full_shared == 0,
            "chain lengths",
        )
    require(r.low <= r.point <= r.high and r.low <= r.full <= r.high, "interval miss")
    if r.calls == r.full_calls:
        require(r.low == r.high == r.point == r.full, "unresolved complete sample")
    if r.low <= 0 < r.high:
        require(r.calls >= LIMIT - 1, "stopped with budget")
    else:
        require((r.point > 0) == (r.full > 0), "settled disagreement")


def read(source):
    table = csv.reader(source, strict=True)
    require(next(table, None) == FIELDS, "invalid header")
    fits, seen = {}, {}
    for cells in table:
        try:
            r = SimpleNamespace(
                **{k: value(k, x) for k, x in zip(FIELDS, cells, strict=True)}
            )
            check(r, seen)
            key = (r.task, r.panel, r.seed)
            require(key not in fits, "duplicate fit")
            r.digest = hashlib.sha256((",".join(cells) + "\n").encode()).hexdigest()
            fits[key] = r
        except ValueError as err:
            raise ValueError(f"line {table.line_num}: {err}") from err
    require(len(fits) == len(TASKS) * len(PANELS) * FITS, "incomplete study")
    return fits


def decisions(r):
    return {
        "short": (False, 0),
        "long": (bool(r.changes), 0),
        "point": (r.point > 0, r.calls),
        "two": (r.two > 0, r.two_calls),
        "full": (r.full > 0, r.full_calls),
        "bounded": (r.low > 0, r.calls),
    }


def estimate(xs):
    return statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))


def panel(group, rows):
    summary = []
    for arm in ARMS:
        selection = [decisions(r)[arm] for r in rows]
        returns = [
            r.j128 if switch else r.j8
            for r, (switch, _) in zip(rows, selection, strict=True)
        ]
        gains = [j - r.j8 for j, r in zip(returns, rows, strict=True)]
        misses = [max(0.0, r.j128 - j) for j, r in zip(returns, rows, strict=True)]
        diffs = [
            (r.j128 if r.low > 0 else r.j8) - j
            for j, r in zip(returns, rows, strict=True)
        ]
        delta, se = estimate(diffs)
        gain, gse = estimate(gains)
        downside, dse = estimate([max(0.0, -g) for g in gains])
        work = sum(calls for _, calls in selection)
        search = sum(
            (r.rows8 + r.roots if arm != "long" else 0)
            + (r.rows128 + r.roots if arm != "short" else 0)
            for r in rows
        )
        summary.append(
            group
            | {
                "arm": arm,
                "n": len(rows),
                "switches": sum(s for s, _ in selection),
                "score": statistics.fmean(returns),
                "gain": gain,
                "gain_se": gse,
                "downside": downside,
                "downside_se": dse,
                "losses": sum(g < -EPS for g in gains),
                "miss": statistics.fmean(misses),
                "missed": sum(g > EPS for g in misses),
                "worst": -min(0.0, min(gains)),
                "worst_seed": rows[gains.index(min(gains))].seed
                if min(gains) < 0
                else "",
                "largest_miss": max(misses),
                "miss_seed": rows[misses.index(max(misses))].seed
                if max(misses) > 0
                else "",
                "bounded_minus_arm": delta,
                "contrast_se": se,
                "search_rows": search,
                "validation_calls": work,
            }
        )
    return summary


def analyze(fits):
    summary, cost, cases = [], [], []
    for task in TASKS:
        for p in PANELS:
            group = {"task": task, "panel": p}
            rows = [fits[task, p, 1000 * p + i] for i in range(FITS)]
            summary.extend(panel(group, rows))
            totals = {
                k: sum(getattr(r, k) for r in rows)
                for k in FIELDS[5:17]
                + ["two_calls", "two_shared", "full_calls", "full_shared"]
                if k not in NUMBERS
            }
            cost.append(
                group
                | totals
                | {
                    "identical": sum(not r.changes for r in rows),
                    "unresolved": sum(r.low <= 0 < r.high for r in rows),
                    "settled_early": sum(
                        r.calls < r.full_calls and not (r.low <= 0 < r.high)
                        for r in rows
                    ),
                    "continued_calls": sum(r.full_calls - r.calls for r in rows),
                    "certified_savings": sum(
                        r.full_calls - r.calls for r in rows if not r.low <= 0 < r.high
                    ),
                    "omitted_full": sum(r.low <= 0 < r.full for r in rows),
                    "omitted_point": sum(r.low <= 0 < r.point for r in rows),
                }
            )
            for r in rows:
                cases.append(
                    group
                    | {
                        "seed": r.seed,
                        "j8": r.j8,
                        "j128": r.j128,
                        "calls": r.calls,
                        "full_calls": r.full_calls,
                        "settled": int(not r.low <= 0 < r.high),
                        **{
                            arm: int(switch)
                            for arm, (switch, _) in decisions(r).items()
                            if arm not in ("short", "long")
                        },
                        "sha256": r.digest,
                    }
                )
    return {"summary": summary, "work": cost, "cases": cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    from leaf_cross import DATA, archive

    with args.raw.open(encoding="utf-8", newline="") as source:
        results = analyze(read(source))
    for name, rows in results.items():
        archive(name, rows, args.write, folder=DATA.parent / "paired-tail")
