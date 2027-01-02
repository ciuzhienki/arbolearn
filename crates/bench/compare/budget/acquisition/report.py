"""Audit both acquisition panels and report the comparisons fixed in protocol.md."""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import fmean, stdev
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from action_cross import EPS, FITS, TASKS, require
from exit import SCORES
from slot_cross import check_moves, count

PANELS = {"description": 31_841_000, "confirmation": 31_842_000}
ARMS = ("pilot", "equal", "exposure", "error")
ADAPTIVE = ARMS[2:]
HEADER = (
    "packet,task,seed,arm,pilot,extra,active,peak,fallback,initial,recurrent,"
    "roots8,edges8,roots128,edges128,j8,j128,pi8,pi128"
)
FIELDS = HEADER.split(",")
COSTS = ("extra", "active", "initial", "recurrent", "edges8", "edges128")
SIZE = FITS * len(ARMS)


def read(path, size):
    with path.open() as f:
        header, *rows = [x.rstrip("\n") for x in f if x.startswith("packet,")] or [""]
    require(
        header == HEADER and len(rows) == size, f"{path}: wrong header or row count"
    )
    return rows


def read_raw(raw):
    logs = {p: read(raw / f"{p}.log", SIZE * len(TASKS)) for p in PANELS}
    return {
        (p, t): logs[p][i * SIZE :][:SIZE] for p in PANELS for i, t in enumerate(TASKS)
    }


# Keep all four policies and work counters on one line per independent fit.
COLUMNS = ["seed", *[f"{a}_{k}" for a in ARMS for k in FIELDS[4:]]]


def save(paths, groups):
    require(not any(p.exists() for p in paths.values()), "results already exist")
    for key, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(COLUMNS)
            for i in range(0, SIZE, len(ARMS)):
                rows = [r.split(",") for r in groups[key][i : i + len(ARMS)]]
                writer.writerow([rows[0][2], *[v for r in rows for v in r[4:]]])


def read_saved(paths):
    groups = {}
    width = len(FIELDS) - 4
    for key, path in paths.items():
        lines = groups[key] = []
        with path.open(newline="") as f:
            reader = csv.reader(f)
            require(next(reader, None) == COLUMNS, "archive header")
            for row in reader:
                require(len(row) == len(COLUMNS), "archive width")
                for i, arm in enumerate(ARMS):
                    offset = 1 + i * width
                    lines.append(
                        ",".join(
                            [
                                "packet",
                                key[1],
                                row[0],
                                arm,
                                *row[offset : offset + width],
                            ]
                        )
                    )
        require(len(lines) == SIZE, "number of fits")
    return groups


def value(name, text):
    if name in ("j8", "j128"):
        require(math.isfinite(float(text)), f"nonfinite {name}")
        return float(text)
    return text if name in ("packet", "task", "arm", "pi8", "pi128") else count(text)


def check(r, known):
    states, _, draws, _ = TASKS[r.task]
    n, adaptive = len(states), r.arm in ADAPTIVE
    require(
        (r.pilot, r.extra) == (3 * draws, draws * (r.arm != "pilot")), "observations"
    )
    require((r.roots8, r.roots128, r.initial) == (n, n, 2 * n * adaptive), "root rows")
    for used, visits in (
        (r.edges8, 8),
        (r.edges128, 128),
        (r.recurrent, 136 * adaptive),
    ):
        low = visits * n if r.task == "Contracts" else n * int(visits > 0)
        require(low <= used <= visits * n, "recurrent rows")
    # Exposure always has weight, since both policies visit a queried state.
    require(r.fallback <= (r.arm == "error"), "unexpected fallback")
    if r.arm in ("pilot", "equal") or r.fallback:
        require(
            (r.active, r.peak) == (r.extra // 16, 16 * (r.extra > 0)),
            "uniform allocation",
        )
    else:
        require(
            r.active <= 2 * n and r.peak <= draws <= r.active * r.peak, "allocation"
        )
    for moves, j in ((r.pi8, r.j8), (r.pi128, r.j128)):
        check_moves(moves, r.task)
        require(SCORES[r.task][0] - EPS <= j <= SCORES[r.task][1] + EPS, "return range")
        # The grids are fixed. Each Contracts seed draws its own rates.
        key = (r.task, r.seed if r.task == "Contracts" else None, moves)
        require(known.setdefault(key, j) == j, "same policy, different returns")
    r.change = r.j128 - r.j8


def audit(groups):
    known, fits = {}, {}
    for (panel, task), lines in groups.items():
        rows = []
        for i, line in enumerate(lines):
            try:
                pairs = zip(FIELDS, line.split(","), strict=True)
                r = SimpleNamespace(**{k: value(k, v) for k, v in pairs})
                fit = task, PANELS[panel] + i // 4, ARMS[i % 4]
                require((r.task, r.seed, r.arm) == fit, f"expected {fit}")
                check(r, known)
            except ValueError as e:
                raise ValueError(f"{panel}: {line[:60]}: {e}") from e
            rows.append(r)
        fits[panel, task] = arms = {arm: rows[i::4] for i, arm in enumerate(ARMS)}
        for equal, a, b in zip(*(arms[arm] for arm in ARMS[1:]), strict=True):
            require(
                a.recurrent == b.recurrent, f"{panel} {task} {a.seed}: shared searches"
            )
            if b.fallback and any(
                getattr(b, k) != getattr(equal, k) for k in FIELDS[11:]
            ):
                raise ValueError(
                    f"{panel} {task} {b.seed}: fallback differs from equal"
                )
    return fits


def signed(xs, panel):
    low, wins, fails = min(xs), sum(x > EPS for x in xs), sum(x < -EPS for x in xs)
    out = {"mean": fmean(xs), "se": stdev(xs) / math.sqrt(len(xs))}
    out |= {"gain": fmean(max(x, 0) for x in xs), "loss": fmean(max(-x, 0) for x in xs)}
    seed = PANELS[panel] + xs.index(low) if fails else "-"
    return out | {"wins": wins, "fails": fails, "worst": low, "seed": seed}


def show(title, rows):
    cells = [list(rows[0])]
    cells += [
        [f"{x:.6g}" if isinstance(x, float) else str(x) for x in r.values()]
        for r in rows
    ]
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    lines = ("  ".join(map(str.ljust, row, widths)).rstrip() for row in cells)
    print(f"\n{title}", *lines, sep="\n")


def report(fits):
    returns, costs, paired, screen = [], [], [], {}
    pairs = [(a, "equal", k) for a in ADAPTIVE for k in ("j128", "j8", "change")]
    pairs += [(a, "pilot", "j128") for a in ARMS[1:]]
    for (panel, task), arms in fits.items():
        for arm, rows in arms.items():
            tag = {"panel": panel, "task": task, "arm": arm}
            for k in ("j8", "j128", "change"):
                stats = signed([getattr(r, k) for r in rows], panel)
                plain = {} if k == "change" else dict.fromkeys(list(stats)[2:], "")
                returns.append(tag | {"metric": k} | stats | plain)
            tag |= {k: fmean(getattr(r, k) for r in rows) for k in COSTS}
            tag |= {
                "peak": max(r.peak for r in rows),
                "fallbacks": sum(r.fallback for r in rows),
            }
            costs.append(tag | {"comparisons": 2 * (arm in ADAPTIVE)})
        for a, b, k in pairs:
            s = signed(
                [
                    getattr(x, k) - getattr(y, k)
                    for x, y in zip(arms[a], arms[b], strict=True)
                ],
                panel,
            )
            paired.append(
                {"panel": panel, "task": task, "arm": a, "minus": b, "metric": k} | s
            )
            if (b, k) == ("equal", "j128"):
                screen[a, panel, task] = s["mean"] * (abs(s["mean"]) > 2 * s["se"])
    show("Returns and change from 8 to 128 visits", returns)
    show("Paired differences (primary: j128 minus equal)", paired)
    show("Cost per fit beyond the pilot (means, maximum peak, total fallbacks)", costs)
    print("\nScreen at two standard errors")
    for a in ADAPTIVE:
        good = [t for t in TASKS if all(screen[a, p, t] > 0 for p in PANELS)]
        bad = [f"{p}/{t}" for p, t in fits if screen[a, p, t] < 0]
        verdict = "consider" if len(good) >= 2 and not bad else "keep equal"
        print(f"{a}  {verdict}  gains in both panels {good}  losses {bad}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="folder with six paired CSVs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--save", type=Path, metavar="RAW", help="extract logs to new CSVs"
    )
    mode.add_argument(
        "--replay", type=Path, metavar="RAW", help="compare all cells to logs"
    )
    args = parser.parse_args()
    paths = {(p, t): args.out / f"{p}-{t.lower()}.csv" for p in PANELS for t in TASKS}
    raw = args.save or args.replay
    groups = read_raw(raw) if raw else read_saved(paths)
    fits = audit(groups)
    if args.save:
        save(paths, groups)
    if raw:
        require(groups == read_saved(paths), "results differ from logs")
    report(fits)


if __name__ == "__main__":
    main()
