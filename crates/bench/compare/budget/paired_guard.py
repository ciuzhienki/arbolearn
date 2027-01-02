"""Export only historical play policies, then check and pair all guard outcomes."""

import argparse
import csv
import math
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import fmean, stdev
from types import SimpleNamespace

from exit import SCORES, changes
from leaf_cross import (
    BUDGETS,
    DATA,
    EPS,
    FITS,
    PANELS,
    TASKS,
    archive,
    check_index,
    read,
    require,
)
from slot_cross import check_moves, count

HERE = DATA.parent / "paired-guard"
INPUT = ["task", "seed", "source", "rows8", "rows128", "short", "long"]
SOURCES = ("A", "B", "AB")
GROUPS = {"cross": ("A", "B"), "AB": ("AB",)}
GUARDS = ("pooled", "pair", "robust")
METHODS = ("short", "long", "one", *GUARDS)
WORK = ("solve", "prior", "critic", *GUARDS)
HEADER = [
    "panel",
    "task",
    "seed",
    "source",
    "draws",
    "roots",
    "rows8",
    "rows128",
    "changed",
    "proof_error",
    *(f"{k}_{unit}" for k in WORK for unit in ("rows", "slots")),
    *(f"{p}_{field}" for p in METHODS for field in ("j", "moves")),
]


def fit_keys():
    for task in TASKS:
        for panel in PANELS:
            for seed in range(1000 * panel, 1000 * panel + FITS):
                yield panel, task, seed


def historical(cases):
    with (
        cases.open(encoding="utf-8", newline="") as raw,
        (DATA / "losses.csv").open(encoding="utf-8", newline="") as original,
    ):
        fits = read(raw)
        check_index(fits, original)
    return fits


def policies(fits):
    for panel, task, seed in fit_keys():
        cell = fits[panel, task, seed]
        for model in "AB":
            short, long = (cell[model, "x", n] for n in BUDGETS)
            yield (
                task,
                seed,
                model,
                short.rows,
                long.rows,
                short.moves["play"],
                long.moves["play"],
            )


def prepare(cases, target):
    index = DATA / "losses.csv"
    require(
        target.resolve() not in (cases.resolve(), index.resolve()),
        "would overwrite source",
    )
    fits = historical(cases)
    with target.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(INPUT)
        writer.writerows(policies(fits))


def sweeps(rows, width, solves=1):
    n, rem = divmod(rows, width)
    require(not rem and solves <= n <= 1025 * solves, "invalid sweep count")
    return n


def check_cost(r):
    states, width, draws, _ = TASKS[r.task]
    require(r.draws == 2 * draws and r.roots == len(states), "wrong fixed costs")
    for n in BUDGETS:
        require(r.roots <= getattr(r, f"rows{n}") <= n * r.roots, "recurrent work")
    forced = r.task == "Contracts"
    live = 9 if forced else r.roots
    require(r.prior_rows == (16 if forced else r.roots * width), "wrong prior scan")
    for stage in WORK:
        rows, slots = (getattr(r, f"{stage}_{k}") for k in ("rows", "slots"))
        require(rows <= slots <= (1 if forced else 3) * rows, "wrong branch count")
    n = sweeps(r.solve_rows, r.prior_rows)
    require(r.solve_slots == n * r.prior_slots, "inconsistent AB solve")
    if r.source == "AB":
        require(r.critic_rows == 0, "duplicate AB critic")
    else:
        n = sweeps(r.critic_rows, r.prior_rows)
        require(
            r.critic_slots % n == 0 and r.critic_slots <= n * r.prior_slots,
            "invalid critic support",
        )
    d = r.changed
    if not d:
        require(
            r.pooled_rows == r.pair_rows == r.robust_rows == r.proof_error == 0,
            "work on unchanged policy",
        )
        return
    sweeps(r.pooled_rows - 2 * d, live)
    sweeps(r.pair_rows - 4 * d, live, 2)
    sweeps(r.robust_rows - 16 * d, 2 * live, 2)


def parse(fields, key, source, history, scores):
    row = dict(zip(HEADER, fields, strict=True))
    _, task, seed = key
    for field, text in row.items():
        if field in ("task", "source") or field.endswith("_moves"):
            continue
        row[field] = (
            float(text)
            if field == "proof_error" or field.endswith("_j")
            else count(text)
        )
    r = SimpleNamespace(**row)
    require(
        (r.panel, r.task, r.seed, r.source) == (*key, source), "unexpected search order"
    )
    require(0 <= r.proof_error <= EPS, "model policy improvement failed")
    require(
        changes(r.short_moves, r.long_moves) == r.changed, "wrong disagreement count"
    )
    check_cost(r)
    lo, hi = SCORES[task]
    for method in METHODS:
        moves, j = getattr(r, method + "_moves"), getattr(r, method + "_j")
        check_moves(moves, task)
        require(lo - EPS <= j <= hi + EPS, "invalid return")
        identity = task, seed if task == "Contracts" else None, moves
        require(scores.setdefault(identity, j) == j, "inconsistent true score")
    for s, t, p, h, v in zip(
        r.short_moves,
        r.long_moves,
        r.pooled_moves,
        r.pair_moves,
        r.robust_moves,
        strict=True,
    ):
        require({p, h, v} <= {s, t}, "guard chose third action")
        require(v == s or p == h == t, "unconfirmed robust switch")
    if source != "AB":
        for method, n in zip(("short", "long"), BUDGETS, strict=True):
            old = history[source, "x", n]
            require(
                getattr(r, f"rows{n}") == old.rows
                and getattr(r, method + "_moves") == old.moves["play"]
                and getattr(r, method + "_j") == old.scores["play"],
                "altered historical recommendation",
            )
    return r


def check_fit(group):
    for field in ("solve_rows", "solve_slots", "prior_slots", "one_moves"):
        require(
            len({getattr(r, field) for r in group.values()}) == 1,
            f"inconsistent {field}",
        )
    # Given S and L the filters use only the two fitted tables.
    previous = {}
    for r in group.values():
        key = r.short_moves, r.long_moves
        checks = tuple(
            getattr(r, g + "_" + k) for g in GUARDS for k in ("moves", "rows", "slots")
        )
        require(
            previous.setdefault(key, checks) == checks,
            "changed guard for identical proposals",
        )
    supports = []
    for source in "AB":
        row = group[source]
        supports.append(row.critic_slots // (row.critic_rows // row.prior_rows))
    require(group["AB"].prior_slots <= sum(supports), "pooled support exceeds union")


def deployment(r, method):
    search = method != "one"
    guard = method in GUARDS
    budgets = BUDGETS if guard else {"short": (8,), "long": (128,), "one": ()}[method]
    units = {
        f"{k}_{field}": getattr(r, f"{k}_{field}") if k == "solve" or search else 0
        for k in ("solve", "prior", "critic")
        for field in ("rows", "slots")
    }
    for k in ("rows", "slots"):
        units["guard_" + k] = getattr(r, method + "_" + k) if guard else 0
    initial = len(budgets) * r.roots
    recurrent = sum(getattr(r, f"rows{n}") for n in budgets)
    slots = sum(v for k, v in units.items() if k.endswith("_slots"))
    return units | {
        "initial": initial,
        "recurrent": recurrent,
        "cost": slots + initial + recurrent,
    }


def outcomes(r, method):
    j = getattr(r, method + "_j")
    earned = max(0.0, r.long_j - r.short_j)
    gap = j - r.short_j
    return {
        "j": j,
        "loss": max(0.0, -gap),
        "event": int(gap < -EPS),
        "retained": min(max(0.0, gap), earned),
        "available": earned,
        "switches": changes(r.short_moves, getattr(r, method + "_moves")),
        **deployment(r, method),
    }


def within_fit(group):
    result = {}
    for name, sources in GROUPS.items():
        for method in METHODS:
            directions = [outcomes(group[s], method) for s in sources]
            result[name, method] = {
                k: fmean(r[k] for r in directions) for k in directions[0]
            }
    return result


def estimate(values):
    return fmean(values), stdev(values) / math.sqrt(len(values))


def summarize(seed_data, arm):
    group, method = arm
    cases = [r[arm] for r in seed_data.values()]
    worst = max(seed_data, key=lambda s: seed_data[s][arm]["loss"])
    out = {
        "group": group,
        "method": method,
        "fits": len(cases),
        "directions": len(cases) * len(GROUPS[group]),
        "events": round(len(GROUPS[group]) * math.fsum(r["event"] for r in cases)),
        "worst": seed_data[worst][arm]["loss"],
        "worst_seed": worst,
    }
    for k in cases[0]:
        vals = [r[k] for r in cases]
        out[k] = fmean(vals)
        if k in ("j", "loss", "retained", "available", "switches", "event", "cost"):
            out[k + "_se"] = estimate(vals)[1]
    return out


def comparison(seed_data, group, other):
    out = {"group": group, "control_group": other[0], "control": other[1]}
    for k in ("j", "loss", "cost"):
        values = [r[group, "robust"][k] - r[other][k] for r in seed_data.values()]
        out["delta_" + k], out[k + "_se"] = estimate(values)
    return out


def screen(rows):
    require(bool(rows), "empty screen")
    group = rows[0]["group"]
    require(group in GROUPS and all(r["group"] == group for r in rows), "mixed groups")
    cells = {(r["control_group"], r["control"]): r for r in rows}
    expected = set(product(GROUPS, METHODS)) - {(group, "robust")}
    require(len(cells) == len(rows) and set(cells) == expected, "incomplete screen")
    short, long = cells[group, "short"], cells[group, "long"]
    return {
        "loss": long["delta_loss"] + 2 * long["loss_se"] < 0,
        "long": long["delta_j"] >= 0,
        "short": short["delta_j"] - 2 * short["j_se"] > 0,
        "cost": all(r["delta_j"] > 0 for r in rows if r["delta_cost"] > 0),
    }


def analyze(stream, history, on_fit=None):
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == HEADER, "wrong guard header")
    cases, summary, contrasts = [], [], []
    scores, batch = {}, {}
    for key in fit_keys():
        panel, task, seed = key
        group, digest = {}, sha256()
        for source in SOURCES:
            fields = next(reader, None)
            require(fields is not None, "missing source")
            try:
                group[source] = parse(fields, key, source, history[key], scores)
                digest.update((",".join(fields) + "\n").encode())
            except ValueError as exc:
                raise ValueError(f"line {reader.line_num}: {exc}") from exc
        check_fit(group)
        if on_fit is not None:
            on_fit(group)
        fit = within_fit(group)
        batch[seed] = fit
        label = {"panel": panel, "task": task}
        cases.append(
            {
                **label,
                "seed": seed,
                "draws": group["AB"].draws,
                "AB_rows8": group["AB"].rows8,
                "AB_rows128": group["AB"].rows128,
                "proof_error": max(r.proof_error for r in group.values()),
                "one": group["AB"].one_j,
                **{
                    f"{s}_{m}": getattr(r, m + "_j")
                    for s, r in group.items()
                    for m in METHODS
                    if m != "one"
                },
                **{f"{g}_{m}_cost": r["cost"] for (g, m), r in fit.items()},
                "sha256": digest.hexdigest(),
            }
        )
        if len(batch) == FITS:
            summary.extend(label | summarize(batch, arm) for arm in fit)
            for name in GROUPS:
                contrasts.extend(
                    label | comparison(batch, name, arm)
                    for arm in fit
                    if arm != (name, "robust")
                )
            batch = {}
    require(next(reader, None) is None, "extra result")
    return {"cases": cases, "summary": summary, "contrasts": contrasts}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    export = commands.add_parser("prepare")
    export.add_argument("cases", type=Path)
    export.add_argument("output", type=Path)
    run = commands.add_parser("analyze")
    run.add_argument("cases", type=Path)
    run.add_argument("results", type=Path)
    run.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args.cases, args.output)
    else:
        with args.results.open(encoding="utf-8", newline="") as f:
            tables = analyze(f, historical(args.cases))
        cases = tables["cases"]
        print("observations", sum(r["draws"] for r in cases))
        print("AB recurrent rows", sum(r["AB_rows8"] + r["AB_rows128"] for r in cases))
        for panel, task, group in product(PANELS, TASKS, GROUPS):
            rows = [
                r
                for r in tables["contrasts"]
                if (r["panel"], r["task"], r["group"]) == (panel, task, group)
            ]
            print(panel, task, group, screen(rows))
        for name, rows in tables.items():
            archive(name, rows, args.write, folder=HERE)


if __name__ == "__main__":
    main()
