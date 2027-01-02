"""Validate --leaf-cross and pair the two model directions within each fit.

See docs/performance/budget/leaf-cross/protocol.md. The diagnostic cells use allocation first, then the prediction source on the same visits.
"""

import argparse
import csv
import io
import math
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

from action_cross import EPS, FITS, KEY, TASKS, require, summarize
from exit import SCORES, changes
from slot_cross import BUDGETS, check_moves, count

DATA = Path(__file__).resolve().parents[4] / "docs/performance/budget/leaf-cross"
PANELS = (9300, 9301)
SEARCHES = tuple(product("AB", "sx", BUDGETS))
POLICIES = ("play", "s", "x", "one_s", "one_x")
HEADER = [
    *KEY,
    "model",
    "alloc",
    "budget",
    "trust",
    "draws_a",
    "draws_b",
    "roots",
    "rows",
    "visited",
    "identity_error",
    "chain_error",
    *(f"{p}_{k}" for p in POLICIES for k in ("j", "moves")),
]


class Result(NamedTuple):
    rows: int
    visited: int
    identity: float
    chain: float
    scores: dict[str, float]
    moves: dict[str, str]
    raw: bytes


def parse(row, seen):
    panel, task, seed = count(row["panel"]), row["task"], count(row["seed"])
    require(panel in PANELS and task in TASKS, "unexpected panel or task")
    require(0 <= seed - 1000 * panel < FITS, "unexpected seed")
    model, alloc, budget = row["model"], row["alloc"], count(row["budget"])
    require((model, alloc, budget) in SEARCHES, "unexpected search")
    states, width, draws, scale = TASKS[task]
    require(count(row["draws_a"]) == count(row["draws_b"]) == draws, "wrong draws")
    trust = float(row["trust"])
    require(abs(trust - scale) <= EPS, "wrong calibration")
    require(seen.setdefault(task, trust) == trust, "changed calibration")
    roots, rows, visited = (count(row[k]) for k in ("roots", "rows", "visited"))
    require(roots == len(states), "wrong roots")
    require(roots <= visited <= roots * width, "impossible coverage")
    require(visited <= rows <= roots * budget, "impossible recurrent rows")
    identity, chain = (float(row[k + "_error"]) for k in ("identity", "chain"))
    require(0 <= identity <= EPS, "Q reconstruction error")
    require(0 <= chain <= (EPS if task == "Contracts" else 0), "chain error")

    scores = {p: float(row[f"{p}_j"]) for p in POLICIES}
    moves = {p: row[f"{p}_moves"] for p in POLICIES}
    lo, hi = SCORES[task]
    for p in POLICIES:
        check_moves(moves[p], task)
        require(lo - EPS <= scores[p] <= hi + EPS, "invalid score")
        key = task, seed if task == "Contracts" else None, moves[p]
        require(seen.setdefault(key, scores[p]) == scores[p], "inconsistent score")
    if task == "Contracts":
        require(moves["s"] == moves["one_s"], "matched chain changed its action")
    # The production recommendation need not pick a visited root action.
    minimum = sum(len({moves[p][s] for p in POLICIES[1:]}) for s in states)
    require(visited >= minimum, "diagnostic policies exceed support")
    raw = (",".join(row[k] for k in HEADER) + "\n").encode()
    result = Result(rows, visited, identity, chain, scores, moves, raw)
    return (panel, task, seed), (model, alloc, budget), result


def check_support(task, runs):
    # With the critic held fixed, a one-step choice can only change at states where a root action was missing in at least one search.
    states, width, _, _ = TASKS[task]
    size = len(states) * width
    for model in "AB":
        rows = [r for (m, _, _), r in runs.items() if m == model]
        for a, b in combinations(rows, 2):
            missing = 2 * size - a.visited - b.visited
            changed = sum(
                a.moves["one_s"][s] != b.moves["one_s"][s]
                or a.moves["one_x"][s] != b.moves["one_x"][s]
                for s in states
            )
            require(changed <= missing, "changed more states than missing actions")
            if not changed or size not in (a.visited, b.visited):
                continue
            full, partial = (a, b) if a.visited == size else (b, a)
            # A reduced maximum can admit lower indices into the tie tolerance. A higher index requires the old winner to be absent.
            absent = {
                (s, full.moves[p][s])
                for p in ("one_s", "one_x")
                for s in states
                if full.moves[p][s] < partial.moves[p][s]
            }
            require(len(absent) <= missing, "too many absent one-step winners")
            require(
                all(partial.moves[p][s] != x for s, x in absent for p in POLICIES[1:]),
                "one-step winner still on support",
            )


def read(stream):
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == HEADER, "unexpected leaf experiment header")
    fits, seen = defaultdict(dict), {}
    for cells in reader:
        try:
            key, search, result = parse(dict(zip(HEADER, cells, strict=True)), seen)
            require(search not in fits[key], "duplicate search")
            fits[key][search] = result
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
    for (_, task, seed), runs in fits.items():
        require(len(runs) == len(SEARCHES), f"incomplete fit {task} {seed}")
        check_support(task, runs)
    return fits


def endpoints(short, long):
    gain = long - short
    return {
        "j8": short,
        "j128": long,
        "gain": gain,
        "loss": max(0.0, -gain),
        "event": int(gain < -EPS),
    }


def effects(cells):
    """Decompose an endpoint, including any clipping, in both orders."""
    delta = cells["play_x"] - cells["play_s"]
    out = {"play_delta": delta}
    for name in ("q", "one"):
        ss, sx, xs, xx = (cells[f"{name}_{cell}"] for cell in ("ss", "sx", "xs", "xx"))
        direct = ((sx - ss) + (xx - xs)) / 2
        alloc = ((xs - ss) + (xx - sx)) / 2
        require(abs(direct + alloc - (xx - ss)) <= EPS, "inconsistent decomposition")
        out[f"{name}_delta"] = xx - ss
        out[f"{name}_direct"] = direct
        out[f"{name}_alloc"] = alloc
    out["play_minus_q"] = delta - out["q_delta"]
    for term in ("direct", "alloc"):
        out[f"q_minus_one_{term}"] = out[f"q_{term}"] - out[f"one_{term}"]
    return out


def direction(runs, model):
    result = defaultdict(dict)
    for alloc in "sx":
        early, late = (runs[model, alloc, b] for b in BUDGETS)
        for p in POLICIES:
            if p == "play":
                name = f"play_{alloc}"
            else:
                source = "one" if p.startswith("one_") else "q"
                name = f"{source}_{alloc}{p[-1]}"
            for metric, val in endpoints(early.scores[p], late.scores[p]).items():
                result[metric][name] = val
    return result


def paired(runs):
    # A/B are paired directions of one fit. Clip losses before averaging.
    a, b = (direction(runs, m) for m in "AB")
    losses = {
        f"{model}_{name}": loss
        for model, side in (("a", a), ("b", b))
        for name, loss in side["loss"].items()
    }
    stats = {}
    for metric, left in a.items():
        means = {name: (x + b[metric][name]) / 2 for name, x in left.items()}
        for contrast, value in (means | effects(means)).items():
            stats[metric, contrast] = value
    digest = sha256()
    for search in SEARCHES:
        digest.update(runs[search].raw)
    # Keep both endpoints of the primary comparison. Together with the directional losses they reproduce the screen without the raw policies.
    primary = {f"q_delta_{k}": stats[k, "q_delta"] for k in ("j8", "j128", "gain")}
    return stats, losses | primary | {"sha256": digest.hexdigest()}


def check_index(fits, index):
    """Match every eight-row fit to its loss archive before follow-up work."""
    expected = len(PANELS) * len(TASKS) * FITS
    seen = set()
    for row in csv.DictReader(index, strict=True):
        key = int(row["panel"]), row["task"], int(row["seed"])
        require(key not in seen and key in fits, "unmatched fit")
        seen.add(key)
        _, loss = paired(fits[key])
        require(all(row[k] == str(v) for k, v in loss.items()), f"changed fit {key}")
        require(row["draws"] == str(2 * TASKS[key[1]][2]), "changed draw count")
    require(len(seen) == len(fits) == expected, "incomplete index")


def work(task, search, searches):
    model, alloc, budget = search
    runs = searches[search]
    other = searches[model, "x" if alloc == "s" else "s", budget]
    states, width, _, _ = TASKS[task]
    size = len(states) * width
    counts = {
        "model": model,
        "alloc": alloc,
        "budget": budget,
        "searches": len(runs),
        "roots": len(states) * len(runs),
        "visits": len(states) * len(runs) * budget,
        "rows": sum(r.rows for r in runs),
        "visited": sum(r.visited for r in runs),
        "missing": sum(size - r.visited for r in runs),
        "complete": sum(r.visited == size for r in runs),
        "max_identity_error": max(r.identity for r in runs),
        "max_chain_error": max(r.chain for r in runs),
    }
    for name, x, y in (
        ("play_q", "play", alloc),
        ("q_s_x", "s", "x"),
        ("one_s_x", "one_s", "one_x"),
        ("s_one_s", "s", "one_s"),
        ("x_one_x", "x", "one_x"),
    ):
        counts[name + "_moves"] = sum(changes(r.moves[x], r.moves[y]) for r in runs)
    # Compare allocations at a fixed reread. Using this row's allocation as reread source covers both orders once over the two allocations.
    for name, p in (("q", alloc), ("one", f"one_{alloc}")):
        counts[name + "_realloc_moves"] = sum(
            changes(r.moves[p], t.moves[p]) for r, t in zip(runs, other, strict=True)
        )
    return counts


def analyze(stream):
    fits = read(stream)
    losses, summary, costs = [], [], []
    for panel in PANELS:
        for task in TASKS:
            key = {"panel": panel, "task": task}
            values, runs = defaultdict(dict), defaultdict(list)
            for seed in range(panel * 1000, panel * 1000 + FITS):
                cell = fits.get((panel, task, seed))
                require(cell is not None, f"missing fit {task} {seed}")
                stats, loss = paired(cell)
                for k, value in stats.items():
                    values[k][seed] = [value]
                for search in SEARCHES:
                    runs[search].append(cell[search])
                losses.append(key | {"seed": seed, "draws": 2 * TASKS[task][2]} | loss)
            for (metric, name), data in values.items():
                summary.append(key | {"metric": metric, "name": name} | summarize(data))
            for search in SEARCHES:
                costs.append(key | work(task, search, runs))
    return {"losses": losses, "summary": summary, "work": costs}


def screen(summary):
    expected = set(product(PANELS, ("Lake", "Cliff"), ("loss", "gain")))
    result = []
    for r in summary:
        if (
            r["name"] != "q_delta"
            or r["task"] == "Contracts"
            or r["metric"] not in ("loss", "gain")
        ):
            continue
        key = (r["panel"], r["task"], r["metric"])
        require(key in expected and r["n"] == FITS, "unexpected screen row")
        expected.remove(key)
        upper = r["mean"] + 2 * r["se"]
        require(math.isfinite(upper) and r["se"] >= 0, "invalid screen estimate")
        result.append(upper < 0 if r["metric"] == "loss" else upper >= 0)
    require(not expected, "incomplete screen")
    return all(result)


def archive(name, rows, write, *, folder=DATA):
    file = folder / f"{name}.csv"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = buf.getvalue().encode()
    if write:
        file.write_bytes(raw)
    require(file.read_bytes() == raw, f"changed {file.name}")
    print(file.name, len(rows))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args(argv)
    try:
        with args.cases.open(encoding="utf-8", newline="") as source:
            tables = analyze(source)
        print("screen", screen(tables["summary"]))
        print("draws", sum(r["draws"] for r in tables["losses"]))
        for k in ("roots", "visits", "rows"):
            print(k, sum(r[k] for r in tables["work"]))
        for name, rows in tables.items():
            archive(name, rows, args.write)
    except (ValueError, OSError, OverflowError, csv.Error) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
