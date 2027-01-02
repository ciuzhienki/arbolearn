"""Pair --chance-cross or --chance-leaders. See docs/performance/budget/chance-cross/."""

import argparse
import csv
import math
from collections import defaultdict
from hashlib import sha256
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace

from action_cross import EPS, FITS, KEY, TASKS, require, summarize
from exit import SCORES, changes, value
from leaf_cross import DATA, archive, endpoints
from slot_cross import BUDGETS, check_moves

HERE = DATA.parent / "chance-cross"
PANELS = (9400, 9401)
POLICIES = ("play", "q", "fixed", "new_q", "new_play")
WORK = ("roots", "rows", "new_rows", "visited", "new_visited")
CHECKS = ("error", "chance", "new_chance")
HEADER = [
    *KEY,
    "budget",
    "trust",
    "draws_a",
    "draws_b",
    "slots",
    *WORK,
    *CHECKS,
    *(f"{p}_{k}" for p in POLICIES for k in ("j", "moves")),
]
LEADERS = [
    "dropped",
    "leader_j",
    "leader_moves",
    "new_dropped",
    "new_leader_j",
    "new_leader_moves",
]


def check(r, seen):
    require(r.task in TASKS and r.panel in PANELS, "unexpected group")
    require(0 <= r.seed - r.panel * 1000 < FITS and r.budget in BUDGETS, "bad run")
    states, width, draws, trust = TASKS[r.task]
    require(abs(r.trust - trust) <= EPS, "wrong prior calibration")
    require(seen.setdefault(r.task, r.trust) == r.trust, "changed calibration")
    require(r.draws_a == r.draws_b == draws and r.roots == len(states), "fit size")
    require(r.slots <= r.roots * width * 3 and r.slots != 1, "chance slots")
    # The short halving plan covers at most four actions. Both grids fit.
    covered = min(width, 4 if r.budget == 8 else width) * r.roots
    require(r.visited == r.new_visited == covered, "visit coverage")
    for n in (r.rows, r.new_rows):
        require(covered <= n <= r.budget * r.roots, "recurrent work")
    require(0 <= r.error <= EPS and 0 <= r.new_chance <= EPS, "replay residual")
    require(0 <= r.chance < math.inf, "invalid chance term")
    if not r.chance:
        require(r.fixed_moves == r.q_moves, "zero correction changed ranking")
    if r.task == "Contracts":
        require(r.slots == r.chance == r.new_chance == 0, "chance in forced chain")
        require(
            r.play_moves == r.new_play_moves and r.q_moves == r.new_q_moves, "chain"
        )
        require(r.rows == r.new_rows == r.budget, "chain work")
    policies = POLICIES
    if hasattr(r, "leader_moves"):
        policies += ("leader", "new_leader")
        require(r.dropped <= changes(r.q_moves, r.leader_moves), "removed Q count")
        require(
            r.new_dropped <= changes(r.new_q_moves, r.new_leader_moves),
            "removed centered Q count",
        )
        if r.task == "Contracts":
            require(
                r.leader_moves == r.new_leader_moves and r.dropped == r.new_dropped,
                "chain leaders",
            )
    lo, hi = SCORES[r.task]
    for p in policies:
        moves, score = getattr(r, p + "_moves"), getattr(r, p + "_j")
        check_moves(moves, r.task)
        key = r.task, r.seed if r.task == "Contracts" else None, moves
        require(lo - EPS <= score <= hi + EPS, "score outside task bounds")
        require(seen.setdefault(key, score) == score, "inconsistent score")


def read(stream, leaders=False):
    reader = csv.reader(stream, strict=True)
    columns = HEADER + LEADERS if leaders else HEADER
    require(next(reader, None) == columns, "unexpected header")
    fits, seen = defaultdict(dict), {}
    for cells in reader:
        try:
            run = SimpleNamespace(
                **{
                    k: float(x) if k in CHECKS else value(k, x)
                    for k, x in zip(columns, cells, strict=True)
                }
            )
            check(run, seen)
            pair = fits[run.panel, run.task, run.seed]
            require(run.budget not in pair, "duplicate budget")
            run.raw = (",".join(cells) + "\n").encode()
            if leaders:
                run.original = (",".join(cells[: len(HEADER)]) + "\n").encode()
            pair[run.budget] = run
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
    for pair in fits.values():
        require(len(pair) == 2, "missing budget")
        require(pair[8].slots == pair[128].slots, "changed chance slots")
    return fits


def effects(y):
    direct = y["fixed"] - y["q"]
    allocation = y["new_q"] - y["fixed"]
    readout = (y["new_play"] - y["new_q"]) - (y["play"] - y["q"])
    total = y["new_play"] - y["play"]
    require(abs(direct + allocation + readout - total) <= EPS, "decomposition")
    return {
        "direct": direct,
        "allocation": allocation,
        "readout": readout,
        "total": total,
    }


def work(runs, budget):
    out = {k: sum(getattr(r, k) for r in runs) for k in WORK}
    out.update({k: max(getattr(r, k) for r in runs) for k in CHECKS})
    for a, b in zip(POLICIES, (*POLICIES[1:], "play"), strict=True):
        out[f"{a}_to_{b}"] = sum(
            changes(getattr(r, a + "_moves"), getattr(r, b + "_moves")) for r in runs
        )
    return {"budget": budget, "visits": budget * out["roots"], **out}


def verify_prefix(fits, index):
    seen = set()
    for row in csv.DictReader(index, strict=True):
        key = int(row["panel"]), row["task"], int(row["seed"])
        require(key in fits and key not in seen, "unmatched fit")
        seen.add(key)
        digest = sha256(b"".join(fits[key][n].original for n in BUDGETS))
        require(row["sha256"] == digest.hexdigest(), f"changed original fit {key}")
    require(len(seen) == len(fits), "missing original fit")


def leader_counts(runs, budget):
    out = {"budget": budget, "roots": sum(r.roots for r in runs)}
    for prefix in ("", "new_"):
        q, leader, play = (
            attrgetter(f"{prefix}{p}_moves") for p in ("q", "leader", "play")
        )
        removed = sum(getattr(r, prefix + "dropped") for r in runs)
        changed = sum(changes(q(r), leader(r)) for r in runs)
        out[prefix + "dropped"] = removed
        out[prefix + "retied"] = changed - removed
        out[prefix + "rescored"] = sum(changes(leader(r), play(r)) for r in runs)
    return out


def original(a, b):
    case, data = {"draws": a.draws_a + a.draws_b, "slots": a.slots}, {}
    for p in POLICIES:
        data[p] = endpoints(getattr(a, p + "_j"), getattr(b, p + "_j"))
        for k in ("j8", "j128"):
            case[f"{p}_{k}"] = data[p][k]
    stats = {}
    for metric in data["play"]:
        y = {p: data[p][metric] for p in POLICIES}
        stats[metric] = y | effects(y)
    return case, stats


def retention(a, b):
    opportunity = max(0.0, a.new_play_j - a.play_j)
    case = {"opportunity": opportunity}
    stats = defaultdict(dict)
    for p in ("q", "leader", "play"):
        for row, n in ((a, 8), (b, 128)):
            for prefix in ("", "new_"):
                key = f"{prefix}j{n}"
                stats[key][p] = getattr(row, prefix + p + "_j")
                if p == "leader":
                    case[key] = stats[key][p]
        u, v = stats["j128"][p], stats["new_j128"][p]
        stats["gain"][p] = v - a.new_play_j
        stats["loss"][p] = max(0.0, a.new_play_j - v)
        stats["retained"][p] = min(opportunity, max(0.0, v - a.play_j))
        stats["matched"][p] = min(opportunity, max(0.0, v - u))
    for y in stats.values():
        y["filter"] = y["leader"] - y["q"]
        y["rescore"] = y["play"] - y["leader"]
    return case, stats


def analyze(stream, leaders=False):
    fits = read(stream, leaders)
    require(len(fits) == len(PANELS) * len(TASKS) * FITS, "incomplete panels")
    if leaders:
        with (HERE / "cases.csv").open(encoding="utf-8", newline="") as index:
            verify_prefix(fits, index)
    study, count, prefix = (
        (retention, leader_counts, "leaders-") if leaders else (original, work, "")
    )
    cases, summary, costs = [], [], []
    for task in TASKS:
        for panel in PANELS:
            group = {"panel": panel, "task": task}
            values, runs = defaultdict(dict), defaultdict(list)
            for seed in range(panel * 1000, panel * 1000 + FITS):
                a, b = (fits[panel, task, seed][n] for n in BUDGETS)
                for r in (a, b):
                    runs[r.budget].append(r)
                case, stats = study(a, b)
                cases.append(
                    group
                    | {"seed": seed}
                    | case
                    | {"sha256": sha256(a.raw + b.raw).hexdigest()}
                )
                for metric, row in stats.items():
                    for name, x in row.items():
                        values[metric, name][seed] = [x]
            for (metric, name), cells in values.items():
                summary.append(
                    group | {"metric": metric, "name": name} | summarize(cells)
                )
            costs.extend(group | count(runs[n], n) for n in BUDGETS)
    return {
        prefix + "cases": cases,
        prefix + "summary": summary,
        prefix + "work": costs,
    }


def screen(summary):
    scores = []
    for panel in PANELS:
        for task in ("Lake", "Cliff"):
            rows = {
                r["metric"]: r
                for r in summary
                if (r["panel"], r["task"], r["name"]) == (panel, task, "total")
            }
            loss, gain = rows["loss"], rows["gain"]
            scores.append(
                loss["mean"] + 2 * loss["se"] < 0
                and gain["mean"] + 2 * gain["se"] >= 0
                and rows["j128"]["mean"] >= 0
            )
    return all(scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("--leaders", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    try:
        with args.cases.open(encoding="utf-8", newline="") as source:
            tables = analyze(source, args.leaders)
        if not args.leaders:
            print("screen", screen(tables["summary"]))
        for name, rows in tables.items():
            archive(name, rows, args.write, folder=HERE)
    except (ValueError, OSError, OverflowError, csv.Error) as exc:
        cli.error(str(exc))
