"""Check the frozen exit experiment and summarize paired fits on stdout.

See docs/performance/budget/exit-protocol.md. S and P are shared by both
budgets. Suffix 128 denotes full search, r denotes the reserved budget.
A-B compares A minus B. Loss is max(0, S's return minus policy return).
The positive count for a loss gives its frequency out of n. The deployment
screen compares the median and nearest-rank p95 of each arm separately.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from action_cross import EPS, FITS, GAMMA, KEY, TASKS, require, summarize
from slot_cross import check_moves, count

PANELS = (9020, 9021)
ARMS = ("L128", "X128", "Lr", "Xr")
POLICIES = "splcjxh"
SHARED = [
    "trust",
    "draws_a",
    "draws_b",
    "roots",
    "live",
    "legal_rows",
    "bound",
    "reserved",
    "s_rows",
]
POST = [
    "differ",
    "paired_slots",
    "targets",
    "target_slots",
    "loops",
    "max_self",
    "exit_error",
    "x_rows",
    "x_slots",
]
CASES = [
    *KEY,
    "budget",
    *SHARED,
    "l_rows",
    *POST,
    *(f"{p}_{field}" for p in POLICIES for field in ("j", "moves")),
]
COSTS = [
    *KEY,
    "order",
    "arm",
    "budget",
    "roots",
    "l_rows",
    "scan_rows",
    "post_rows",
    "post_slots",
    "moves",
    "ns",
]
SCORES = {"Lake": (0, 1), "Cliff": (-1000, -1), "Contracts": (0, 9)}


def value(name, text):
    if name in ("task", "arm") or name.endswith("moves"):
        return text
    if name in ("trust", "max_self", "exit_error") or name.endswith("_j"):
        x = float(text)
        require(math.isfinite(x), f"nonfinite {name}")
        return x
    return count(text)


def records(stream, columns):
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == columns, "unexpected CSV header")
    for fields in reader:
        try:
            data = {k: value(k, v) for k, v in zip(columns, fields, strict=True)}
            row = SimpleNamespace(**data)
            require(row.task in TASKS and row.panel in PANELS, "unexpected group")
            require(0 <= row.seed - 1000 * row.panel < FITS, "unexpected seed")
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
        yield (row.panel, row.task, row.seed), row


def changes(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def check_work(r):
    states, width, draws, scale = TASKS[r.task]
    contracts = r.task == "Contracts"
    require(abs(r.trust - scale) <= EPS, "prior calibration")
    require(r.draws_a == r.draws_b == draws, "draw count")
    require(
        r.roots == len(states) and r.live == (9 if contracts else r.roots),
        "state count",
    )
    require(r.legal_rows == width * r.roots + r.live - r.roots, "legal row count")
    # All live grid states are decisions. Contracts has eight forced rows.
    slots = 1 if contracts else 3
    base = 4 * r.roots + 2 * r.live
    require(
        base <= r.bound <= slots * base and r.bound % 6 == base % 6, "invalid bound"
    )
    require(r.reserved == math.ceil(r.bound / r.roots), "reservation")
    require(r.budget in (128, 128 - r.reserved) and r.budget > 8, "unexpected budget")
    require(r.roots <= r.s_rows <= 8 * r.roots, "short search work")
    require(r.roots <= r.l_rows <= r.budget * r.roots, "search work")
    require(r.differ == changes(r.l_moves, r.p_moves), "disagreement count")
    require(2 * r.differ <= r.paired_slots <= 2 * r.differ * slots, "paired slots")
    require(r.loops <= r.targets <= min(r.live, r.paired_slots), "successor count")
    require(r.targets <= r.target_slots <= r.targets * slots, "successor slots")
    require(r.x_rows == 4 * r.differ + 2 * r.targets, "post rows")
    require(r.x_slots == 2 * (r.paired_slots + r.target_slots) <= r.bound, "post slots")
    require(0 <= r.exit_error <= EPS, "first exit residual")
    require(
        0 <= r.max_self <= GAMMA + EPS and bool(r.max_self) == bool(r.loops),
        "self weight",
    )
    if contracts:
        require(
            r.loops == 2 * r.differ and abs(r.max_self - GAMMA * r.differ) <= EPS,
            "forced loops",
        )
        require(r.x_moves == r.h_moves, "Contracts X/H disagreement")
    else:
        # Every live grid outcome has unit task discount. Its mass is an
        # integer number of observations in a pooled row.
        count_self = r.max_self * (r.draws_a + r.draws_b) / (GAMMA * r.legal_rows)
        require(abs(count_self - round(count_self)) <= EPS, "self weight off grid")
    if not r.loops:
        require(r.j_moves == r.x_moves, "J/X disagreement without loops")
        require(r.exit_error == 0, "residual without loops")
    if not r.targets:
        require(
            r.c_moves == r.j_moves == r.h_moves, "changed continuation without targets"
        )


def check_policy(r, scores):
    low, high = SCORES[r.task]
    for p in POLICIES:
        moves, score = getattr(r, p + "_moves"), getattr(r, p + "_j")
        check_moves(moves, r.task)
        require(low - EPS <= score <= high + EPS, "return outside task bounds")
        # The grids are fixed across fits. Contract payoffs vary by seed.
        key = r.task, r.seed if r.task == "Contracts" else None, moves
        require(
            scores.setdefault(key, score) == score, "same policy scored differently"
        )
        if p in "cjxh":
            require(
                all(
                    m in (l, a)
                    for m, l, a in zip(moves, r.l_moves, r.p_moves, strict=True)
                ),
                "outside proposal pair",
            )


def check_pair(full, reduced, scores):
    for row in (full, reduced):
        check_policy(row, scores)
        check_work(row)
    for k in (*SHARED, "s_moves", "p_moves", "s_j", "p_j"):
        require(getattr(full, k) == getattr(reduced, k), f"changed shared {k}")
    require(
        reduced.l_rows + reduced.x_slots <= 128 * full.roots, "nominal work exceeded"
    )
    # C depends only on local proposals and the common critic.
    for l, r, a, b in zip(
        full.l_moves, reduced.l_moves, full.c_moves, reduced.c_moves, strict=True
    ):
        require(l != r or a == b, "inconsistent local critic choice")
    if full.l_moves == reduced.l_moves:
        for k in (*POST, "j_moves", "x_moves", "h_moves"):
            require(
                getattr(full, k) == getattr(reduced, k),
                f"changed {k} with same incumbent",
            )


def times(full, reduced, rows):
    require(len(rows) == 4, "incomplete deployment timings")
    result = {}
    for t in rows:
        require(t.order < 4, "bad timing order")
        arm = ARMS[(t.seed + t.order) % 4]
        require(arm not in result, "duplicate timing")
        case = reduced if arm.endswith("r") else full
        require(t.arm == arm[0] and case.budget == t.budget, "wrong timing rotation")
        require((t.roots, t.l_rows) == (case.roots, case.l_rows), "timed search work")
        require(t.scan_rows == (0 if arm == "L128" else case.legal_rows), "timed scan")
        post = (case.x_rows, case.x_slots) if t.arm == "X" else (0, 0)
        require((t.post_rows, t.post_slots) == post, "timed post work")
        require(t.moves == getattr(case, t.arm.lower() + "_moves"), "timed policy")
        require(0 < t.ns < 2**128, "invalid duration")
        result[arm] = t.ns
    return {arm + "_ns": result[arm] for arm in ARMS}


def measures(full, reduced):
    out = {k: getattr(full, k) for k in SHARED if k != "trust"}
    out["reduced_budget"] = reduced.budget
    moves = {}

    def contrast(a, b):
        key = a + "-" + b
        out[key] = out[a + "_j"] - out[b + "_j"]
        out[key + "_moves"] = changes(moves[a], moves[b])

    for suffix, r, policies in (("128", full, POLICIES), ("r", reduced, POLICIES[2:])):
        for p in policies:
            name = p.upper() if p in "sp" else p.upper() + suffix
            moves[name] = getattr(r, p + "_moves")
            out[name + "_j"] = score = getattr(r, p + "_j")
            out[name + "_loss"] = max(0.0, full.s_j - score)
        l, x = "L" + suffix, "X" + suffix
        for p in "CJXH":
            contrast(p + suffix, l)
        contrast(x, "J" + suffix)
        out[x + "-L128_loss"] = out[x + "_loss"] - out["L128_loss"]
        out[l + "_rows"] = r.l_rows
        out["C" + suffix + "_slots"] = r.paired_slots
        out["J" + suffix + "_slots"] = 2 * r.paired_slots + r.target_slots
        for k in POST:
            out[x + "_" + k.removeprefix("x_")] = getattr(r, k)
    for p in ("S", "P", "Lr", "Xr"):
        contrast(p, "L128")
    out["Xr-L128_work"] = reduced.l_rows + reduced.x_slots - full.l_rows
    require(
        abs(out["Xr-L128"] - out["Lr-L128"] - out["Xr-Lr"]) <= EPS,
        "deployment identity",
    )
    return out


def analyze(cases, costs=None):
    quality, timing = defaultdict(dict), defaultdict(list)
    for key, r in records(cases, CASES):
        require(r.budget not in quality[key], f"duplicate budget {key}")
        quality[key][r.budget] = r
    if costs is not None:
        for key, t in records(costs, COSTS):
            require(key in quality, f"unmatched timing {key}")
            timing[key].append(t)
    scores = {}
    table = []
    for panel in PANELS:
        for task in TASKS:
            fits = {}
            for seed in range(panel * 1000, panel * 1000 + FITS):
                key = panel, task, seed
                pair = quality.pop(key, {})
                require(
                    len(pair) == 2 and 128 in pair, f"incomplete quality pair {key}"
                )
                full = pair.pop(128)
                reduced = next(iter(pair.values()))
                try:
                    check_pair(full, reduced, scores)
                    fit = measures(full, reduced)
                    if costs is not None:
                        fit.update(times(full, reduced, timing.pop(key, [])))
                except ValueError as exc:
                    raise ValueError(f"{task} {seed}: {exc}") from exc
                fits[seed] = fit
            for metric in next(iter(fits.values())):
                data = {s: [fit[metric]] for s, fit in fits.items()}
                rank = (95 * len(data) - 1) // 100
                p95 = sorted(v[0] for v in data.values())[rank]
                table.append(
                    {
                        "panel": panel,
                        "task": task,
                        "metric": metric,
                        **summarize(data),
                        "p95": p95,
                    }
                )
    return table


def screen(table):
    results = defaultdict(dict)
    for r in table:
        results[r["panel"], r["task"]][r["metric"]] = r
    timed = all("Xr_ns" in metrics for metrics in results.values())
    robust = set(TASKS)
    failed = []
    for panel in PANELS:
        for task in TASKS:
            rows = results[panel, task]
            for policy in ("X128", "Xr"):
                gain = rows[policy + "-L128"]
                if gain["mean"] < 0:
                    failed.append(f"{panel} {task} {policy} negative mean")
                if gain["min_mean_omit_one"] <= 0:
                    robust.discard(task)
                if rows[policy + "-L128_loss"]["mean"] > 0:
                    failed.append(f"{panel} {task} {policy} greater shortfall")
            if timed:
                for q in ("median", "p95"):
                    if rows["Xr_ns"][q] > rows["L128_ns"][q]:
                        failed.append(f"{panel} {task} slower {q}")
    if len(robust) < 2:
        failed.append("fewer than two tasks robust to each omission on both panels")
    if not timed:
        failed.append("deployment timings unavailable")
    return failed


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path, help="quality CSV from --exit-cross")
    cli.add_argument(
        "costs",
        type=Path,
        nargs="?",
        help="deployment CSV from --exit-cost, required to pass the screen",
    )
    args = cli.parse_args(argv)
    try:
        with args.cases.open(encoding="utf-8", newline="") as cases:
            if args.costs:
                with args.costs.open(encoding="utf-8", newline="") as costs:
                    table = analyze(cases, costs)
            else:
                table = analyze(cases)
    except (ValueError, OSError, OverflowError, csv.Error) as exc:
        cli.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    failed = screen(table)
    print(
        "Advance X" if not failed else "Do not advance X",
        *failed,
        sep="\n",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
