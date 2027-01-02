"""Check exact skill returns, shared work, and the effect of extra rounds."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import fmean

from bench.compare.options.selection.handoff.check import near, self_check
from bench.compare.options.selection.handoff.report import PANELS, TASKS
from bench.compare.options.selection.report import LIMIT, SHAPES, require, value
from bench.compare.options.selection.work import CAPS, counts, orientation, table

PARTS = {
    "smoke": range(998, 999),
    "first": range(1129, 1193),
    "second": range(1193, 1257),
}
FIT = ["o", "k", "u_j", "o_j", "k_j", "ok_j", "ko_j"]
MODES = ("fixed", "original", "extra")
OLD = ("steps", "decisions", "matched_steps", "matched_decisions")
NEW = ("logical", "logical_calls", "spent", "calls")
FIELDS = [
    "task",
    "block",
    *FIT,
    "menu",
    "cap",
    "size",
    "fixed",
    "fixed_pick",
    "original",
    "original_pick",
    *OLD,
    "extra",
    "extra_pick",
    *NEW[2:],
    *NEW[:2],
]


def read(path):
    with path.open(newline="") as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == FIELDS, f"{path} columns")
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), "column count")
    return rows


def exact(row):
    task, o, k = row["task"], row["o"], row["k"]
    empty = "x" * SHAPES[task]
    live = {a for a in "ok" if row[a] != empty}
    require(len(live) < 2 or o != k, "duplicate skill")
    for a in live:
        require("g" in row[a] and set(row[a]) & set("4567"), "invalid skill")
    policies = {"u": (empty,), "o": (o,), "k": (k,), "ok": (o, k), "ko": (k, o)}
    errors = []
    for name, maps in policies.items():
        score = value(task, *maps)
        actual = float(row[name + "_j"])
        require(near(actual, score), f"{name} exact return")
        errors.append(abs(actual - score))
    return live, max(errors)


def prefix(before, after, size):
    """Check just the new rounds, even when the two caps interleave."""
    n, steps, calls, paid, shared = [b - a for a, b in zip(before, after, strict=True)]
    require(n * size <= calls <= steps <= n * size * LIMIT, "logical cost")
    require(n <= shared <= paid <= steps <= size * paid, "shared cost")
    saved = calls - shared
    require(
        calls <= size * shared and 0 <= saved <= steps - paid <= saved * LIMIT,
        "saved decisions",
    )
    # In C, skill IDs are distinct. Only uniform primitive actions can coincide.
    if size <= 3:
        require(steps - paid == saved, "shared skill in C")


def schedule(rows, legal):
    size = len(legal)
    reserve = size * LIMIT if size > 1 else 0
    picks = {}
    prefixes = [(0,) * 5]
    for row in rows:
        cap = int(row["cap"])
        require(int(row["size"]) == size, "menu size")
        fixed, original, extra = (int(row[k]) for k in MODES)
        require(fixed == (cap // reserve if reserve else 0), "fixed count")
        require(fixed <= original <= extra and (reserve or not extra), "round count")
        for mode in MODES:
            n, pick = int(row[mode]), row[mode + "_pick"]
            require(
                pick in legal and picks.setdefault(n, pick) == pick, "prefix choice"
            )
        for bill in ("steps", "spent"):
            unused = cap - int(row[bill])
            require(0 <= unused < reserve if reserve else unused == cap, "budget")
        for n, fields in ((original, OLD), (extra, NEW)):
            prefixes.append((n, *(int(row[k]) for k in fields)))
    prefixes.sort()
    for before, after in pairwise(prefixes):
        prefix(before, after, size)
    return picks


def audit(rows, blocks):
    keys = {(r["task"], int(r["block"]), r["menu"], int(r["cap"])): r for r in rows}
    require(len(keys) == len(rows), "duplicate case")
    expected = set()
    error = 0.0
    for task in TASKS:
        for b in blocks:
            base = keys.get((task, b, "c", CAPS[0]))
            require(base is not None, f"missing C for {task} {b}")
            live, err = exact(base)
            error = max(error, err)
            picks = {}
            for menu in ("c", "h") if len(live) == 2 else ("c",):
                group = []
                for cap in CAPS:
                    key = task, b, menu, cap
                    expected.add(key)
                    require(key in keys, f"missing {key}")
                    row = keys[key]
                    require(all(row[k] == base[k] for k in FIT), f"fit changed {key}")
                    group.append(row)
                legal = live | {"u"} | ({"ok", "ko"} if menu == "h" else set())
                picks[menu] = schedule(group, legal)
            if "h" in picks:
                for n in picks["c"].keys() & picks["h"].keys():
                    require(
                        picks["h"][n] in {"ok", "ko", picks["c"][n]}, "shared choice"
                    )
                for cap in CAPS:
                    c, h = (keys[task, b, m, cap] for m in "ch")
                    require(
                        all(int(h[k]) <= int(c[k]) for k in MODES), "larger menu rounds"
                    )
    require(keys.keys() == expected, "unexpected case")
    return keys, error


def archive(root, raw, write):
    self_check()
    files = {t: root / f"{t}.csv" for t in (*TASKS, "smoke")}
    source = {p: raw / f"fork-{p}.csv" for p in PARTS} if raw else files
    smoke = read(source["smoke"])
    audit(smoke, PARTS["smoke"])
    records = [r for key, path in source.items() if key != "smoke" for r in read(path)]
    blocks = [b for p in PANELS for b in PARTS[p]]
    keys, error = audit(records, blocks)
    print(len(keys), "cases, maximum error", error)

    def ordered(tasks, blocks):
        return [
            keys[t, b, m, cap]
            for t in tasks
            for b in blocks
            for m in "ch"
            for cap in CAPS
            if (t, b, m, cap) in keys
        ]

    if raw:
        for p in PANELS:
            table(source[p], ordered(TASKS, PARTS[p]), False)
    importing = bool(raw and write)
    if importing:
        root.mkdir(parents=True, exist_ok=True)
    table(files["smoke"], smoke, importing)
    for task in TASKS:
        table(files[task], ordered([task], blocks), importing)
    hashes = [
        {"file": p.name, "sha256": sha256(p.read_bytes()).hexdigest()}
        for p in files.values()
    ]
    table(root / "checksums.csv", hashes, importing)
    return keys


def score(row):
    return row | {f"j_{m}": float(row[row[m + "_pick"] + "_j"]) for m in MODES}


def costs(rows):
    out = {"fits": len(rows)}
    for field in (*MODES, *OLD, *NEW):
        out[field] = sum(int(r[field]) for r in rows)
    out["saved_steps"] = out["steps"] - out["matched_steps"]
    out["saved_decisions"] = out["decisions"] - out["matched_decisions"]
    out["more_rounds"] = sum(int(r["extra"]) > int(r["original"]) for r in rows)
    signs = Counter(orientation(r, "original", "extra") for r in rows)
    out.update(wins=signs[1], ties=signs[0], losses=signs[-1])
    return out


def shifts(pairs):
    """Follow each original H versus C result after both menus reinvest."""
    out = {"fits": len(pairs)}
    for field in ("original", "extra"):
        out["h_extra_ge_c_" + field] = sum(
            int(h["extra"]) >= int(c[field]) for c, h in pairs
        )
    matrix = Counter()
    for c, h in pairs:
        signs = []
        for mode in ("original", "extra"):
            j = "j_" + mode
            signs.append(orientation({"j_c": c[j], "j_h": h[j]}, "c", "h"))
        matrix[tuple(signs)] += 1
    labels = {1: "win", 0: "tie", -1: "loss"}
    for i, left in labels.items():
        for j, right in labels.items():
            out[left + "_to_" + right] = matrix[i, j]
    return out


def contrast(key, rows, a, b):
    stats = counts(rows, b, a)
    stats["ties"] = len(rows) - stats["wins"] - stats["losses"]
    return key | {"arm": a, "ref": b} | stats


def results(keys):
    summary, contrasts, transitions = [], [], []
    for part in (*PANELS, "both"):
        blocks = [b for p in PANELS if part in (p, "both") for b in PARTS[p]]
        for cap in CAPS:
            for task in (*TASKS, "all"):
                index = {"part": part, "cap": cap, "task": task}
                cases = [(t, b) for t in TASKS if task in (t, "all") for b in blocks]
                full = [score(keys[t, b, "c", cap]) for t, b in cases]
                pairs = [
                    (c, score(keys[t, b, "h", cap]))
                    for c, (t, b) in zip(full, cases, strict=True)
                    if (t, b, "h", cap) in keys
                ]
                groups = {"c": full}
                if pairs:
                    groups.update(
                        c_pair=[c for c, h in pairs], h_pair=[h for c, h in pairs]
                    )
                    transitions.append(index | shifts(pairs))
                for group, rows in groups.items():
                    key = index | {"group": group}
                    costs_row = key | costs(rows)
                    # Task rewards have different units. Only pool counts.
                    if task != "all":
                        for mode in MODES:
                            field = "j_" + mode
                            costs_row[field] = fmean(r[field] for r in rows)
                        for a, b in (("original", "fixed"), ("extra", "original")):
                            contrasts.append(contrast(key, rows, a, b))
                    summary.append(costs_row)
                if pairs and task != "all":
                    joined = [
                        {"block": c["block"]}
                        | {
                            f"j_{m}_{k}": r["j_" + k]
                            for m, r in (("c", c), ("h", h))
                            for k in MODES
                        }
                        for c, h in pairs
                    ]
                    for a, b in [("h_" + k, "c_" + k) for k in MODES] + [
                        ("h_extra", "c_original")
                    ]:
                        contrasts.append(
                            contrast(index | {"group": "paired"}, joined, a, b)
                        )
    return {"summary": summary, "contrasts": contrasts, "shifts": transitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--raw", type=Path, help="compare with fork-{smoke,first,second}.csv"
    )
    parser.add_argument("--write", action="store_true", help="regenerate tables")
    args = parser.parse_args()
    keys = archive(args.root, args.raw, args.write)
    for name, rows in results(keys).items():
        table(args.root / f"{name}.csv", rows, args.write)
        print(name, len(rows))


if __name__ == "__main__":
    main()
