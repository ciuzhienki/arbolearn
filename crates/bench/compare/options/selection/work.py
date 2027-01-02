"""Check action labels, matched starts, hard costs, and policy quality."""

import argparse
import csv
import io
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import fmean, stdev

from bench.compare.options.selection.report import LIMIT, SHAPES, require, value

TASKS = [task for task in SHAPES if task not in ("dry-standard", "key-visible")]
CAPS = (1536, 6144)
ARMS = ("d", "fd", "fc", "l", "c")
PARTS = {"smoke": range(499, 500), "first": range(501, 565), "second": range(565, 629)}


def check(row):
    task = row["task"]
    cap = int(row["cap"])
    steps = int(row["steps"])
    require(
        16 <= steps <= 16 * LIMIT and 0 < int(row["rows"]) <= 16 * steps, "teacher use"
    )
    labels = {a: row[a] for a in "ok"}
    labels["u"] = "x" * SHAPES[task]
    live = {a for a in "ok" if labels[a] != labels["u"]}
    if len(live) == 2:
        require(labels["o"] != labels["k"], "duplicate")
    for a in live:
        require(set(labels[a]).intersection("4567") and "g" in labels[a], "empty skill")
    exact = {a: float(row[a + "_j"]) for a in "uok"}
    errors = [abs(exact[a] - value(task, label)) for a, label in labels.items()]
    require(all(e < 1e-9 for e in errors), "exact policy score")
    base = 2 * len(live)
    for arm in ARMS:
        n, work, decisions = [
            int(row[arm + "_" + k]) for k in ("n", "work", "decisions")
        ]
        count = base - int(base == 4 and arm in ("c", "fc", "l"))
        quote = LIMIT * (base if arm != "c" else count)
        require(
            n * count <= decisions <= work <= min(cap, n * count * LIMIT),
            "invalid cost",
        )
        if base and arm not in ("fd", "fc"):
            require(cap - work < quote, "unspent affordable round")
        else:
            require(n == (cap // quote if base else 0), "incorrect fixed sample count")
        scores = {"u": 0.0}
        for a in "ok":
            scores[a] = float(row[arm + "_" + a])
            require(
                math.isfinite(scores[a]) and (a in live or scores[a] == 0),
                "invalid score",
            )
        chosen = max(scores, key=scores.get)
        require(chosen == row[arm + "_pick"], "selector")
        row["j_" + arm] = exact[chosen]
    for chain in (("fd", "d"), ("fc", "l", "c")):
        for left, right in pairwise(chain):
            compare_prefix(row, left, row, right)
    if base < 4:
        for left, right in (("fd", "fc"), ("d", "l"), ("d", "c")):
            require(
                all(
                    row[left + "_" + k] == row[right + "_" + k]
                    for k in ("n", "work", "decisions", "pick", "o", "k")
                ),
                "single skill",
            )
    if base == 4:
        same = "o" if int(row["block"]) % 2 else "k"
        require(row["fd_" + same] == row["fc_" + same], "shared-seed estimate")
    row["split"] = base == 4
    return max(errors)


def compare_prefix(a, x, b, y):
    delta = [
        int(b[y + "_" + k]) - int(a[x + "_" + k]) for k in ("n", "decisions", "work")
    ]
    require(0 <= delta[0] <= delta[1] <= delta[2], "decreasing stream")
    if not delta[0]:
        require(
            not any(delta)
            and all(a[x + "_" + k] == b[y + "_" + k] for k in ("o", "k", "pick")),
            "unchanged prefix",
        )


def read(root, part):
    path = root / (part + ".csv")
    with path.open() as src:
        rows = list(csv.DictReader(src))
    keys = {(r["task"], int(r["block"]), int(r["cap"])): r for r in rows}
    expected = {(t, b, c) for t in TASKS for b in PARTS[part] for c in CAPS}
    require(len(rows) == len(expected) and set(keys) == expected, "unexpected panel")
    error = max(check(row) for row in rows)
    for t in TASKS:
        for b in PARTS[part]:
            low, high = [keys[t, b, c] for c in CAPS]
            require(
                all(
                    low[k] == high[k]
                    for k in ("steps", "rows", "o", "k", "o_j", "k_j", "u_j")
                ),
                "fit changed",
            )
            for arm in ARMS:
                compare_prefix(low, arm, high, arm)
    print(part, len(rows), "cases, max exact return error", error)
    return keys


def counts(rows, left, right):
    ds = [r["j_" + right] - r["j_" + left] for r in rows]
    tolerances = [1e-10 * (1 + abs(r["j_" + left])) for r in rows]
    wins = sum(d > e for d, e in zip(ds, tolerances, strict=True))
    losses = sum(d < -e for d, e in zip(ds, tolerances, strict=True))
    n = wins + losses

    def prob(k):
        return sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n

    return {
        "delta": fmean(ds),
        "se": stdev(ds) / math.sqrt(len(rows)) if len(rows) > 1 else "",
        "wins": wins,
        "losses": losses,
        "p": prob(wins),
        "reverse": prob(losses),
        "worst": min(ds),
        "block": rows[ds.index(min(ds))]["block"],
    }


def summarize(part, keys):
    for task in TASKS:
        for cap in CAPS:
            rows = [keys[task, b, cap] for b in PARTS[part]]
            out = {
                "part": part,
                "task": task,
                "cap": cap,
                "split": sum(r["split"] for r in rows),
            }
            for arm in ARMS:
                out[arm + "_j"] = fmean(r["j_" + arm] for r in rows)
                for metric in ("n", "work", "decisions"):
                    field = arm + "_" + metric
                    out[field] = sum(int(r[field]) for r in rows)
            out.update(counts(rows, "d", "c"))
            for left, right in pairwise(ARMS):
                c = counts(rows, left, right)
                for field in ("delta", "wins", "losses"):
                    out[right + "_vs_" + left + "_" + field] = c[field]
            matched = [r for r in rows if int(r["c_work"]) <= int(r["d_work"])]
            out["within"] = len(matched)
            comparison = counts(matched, "d", "c") if matched else {}
            for k in ("delta", "wins", "losses"):
                out["within_" + k] = comparison.get(k, "")
            yield out


def orientation(r, a, b):
    base = r["j_" + a]
    delta = r["j_" + b] - base
    eps = 1e-10 * (1 + abs(base))
    return int(delta > eps) - int(delta < -eps)


COLUMNS = [
    "task",
    "block",
    "cap",
    *[f"{a}_{k}" for a in ARMS for k in ("n", "work", "decisions", "o", "k", "pick")],
]


def exchanged(main, swapped):
    """Keep the second orientation's validation fields only for two proposals."""
    data = []
    for part in ("first", "second"):
        for key, row in read(swapped, part).items():
            old = main[key]
            require(
                all(
                    row[k] == old[k]
                    for k in ("steps", "rows", "o", "k", "u_j", "o_j", "k_j")
                ),
                "different fits",
            )
            if not old["split"]:
                require(row == old, "exchange changed an unsplit case")
                continue
            data.append({k: row[k] for k in COLUMNS})
    return data


def matched(main, path):
    exactly = {k for k, r in main.items() if r["split"]}
    with path.open() as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == COLUMNS, "unexpected exchange columns")
        records = list(reader)
    stats = Counter()
    for record in records:
        task, block, cap = record["task"], int(record["block"]), int(record["cap"])
        key = (task, block, cap)
        exactly.remove(key)
        old = main[key]
        swap = old | record
        check(swap)
        crossed = "k" if block % 2 else "o"
        require(
            old["fd_" + crossed] == swap["fc_" + crossed]
            and swap["fd_" + crossed] == old["fc_" + crossed],
            "exchanged sample mismatch",
        )
        for a, b in (("d", "c"), ("fd", "fc")):
            stats[cap, a, orientation(old, a, b), orientation(swap, a, b)] += 1
    require(not exactly, "missing exchanged cases")
    for a in ("d", "c"):
        changes = Counter()
        for (task, block, cap), small in main.items():
            if cap == CAPS[0]:
                low = small["j_" + a]
                high = main[task, block, CAPS[1]]["j_" + a]
                tol = 1e-10 * (1 + abs(low))
                changes[int(high > low + tol) - int(low > high + tol)] += 1
        print(a, "larger cap wins", changes[1], "losses", changes[-1])
    for cap in CAPS:
        pairs = [row for (_, _, c), row in main.items() if c == cap and row["split"]]
        for name, subset in (
            ("all", pairs),
            (
                "no extra cost",
                [r for r in pairs if int(r["d_work"]) >= int(r["c_work"])],
            ),
            ("equal spend", [r for r in pairs if r["d_work"] == r["c_work"]]),
        ):
            signs = Counter(orientation(r, "d", "c") for r in subset)
            print(cap, name, len(subset), "wins", signs[1], "losses", signs[-1])
        for a in ("d", "fd"):
            table = [[stats[cap, a, i, j] for j in (1, 0, -1)] for i in (1, 0, -1)]
            print(cap, a, "original by exchanged (win, tie, loss)", table)
        for field in ("n", "work", "decisions"):
            print(
                cap,
                field,
                *(sum(int(row[arm + "_" + field]) for row in pairs) for arm in ARMS),
            )


def table(path, rows, write):
    output = io.StringIO()
    writer = csv.DictWriter(output, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if write:
        path.write_text(output.getvalue())
    else:
        require(path.read_text() == output.getvalue(), f"{path.name} mismatch")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--swapped", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.smoke:
        read(args.root, "smoke")
        return
    panels = {part: read(args.root, part) for part in ("first", "second")}
    results = [r for part, keys in panels.items() for r in summarize(part, keys)]
    table(args.root / "summary.csv", results, args.write)
    data = panels["first"] | panels["second"]
    swap = args.root / "swap.csv"
    if args.swapped:
        table(swap, exchanged(data, args.swapped), args.write)
    if args.swapped or not args.write or swap.exists():
        matched(data, swap)


if __name__ == "__main__":
    main()
