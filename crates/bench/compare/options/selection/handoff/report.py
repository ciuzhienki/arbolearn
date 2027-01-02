"""Audit and tabulate the frozen handoff panels. Keep return units task-specific."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from bench.compare.options.selection.handoff import check
from bench.compare.options.selection.report import SHAPES, require
from bench.compare.options.selection.work import CAPS, counts, orientation, table

PANELS = ("first", "second")
CONTRASTS = ("hc", "hf", "fc", "cd", "hd")
# The Rust study emits the two additional controls first.
TASKS = ("dry-standard", "key-visible")
TASKS += tuple(t for t in SHAPES if t not in TASKS)


def read(path):
    with path.open(newline="") as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == check.FIELDS, f"{path} columns")
        return list(reader)


def archive(root, raw, write):
    """Keep each raw row once. Joining the shards recovers the Rust files."""
    check.self_check()
    smoke = read((raw or root) / "smoke.csv")
    check.audit(smoke, check.PARTS["smoke"])
    if raw:
        rows = [r for panel in PANELS for r in read(raw / f"{panel}.csv")]
    else:
        rows = [r for task in TASKS for r in read(root / f"{task}.csv")]
    keys = {(r["task"], int(r["block"]), int(r["cap"])): r for r in rows}
    blocks = [b for part in PANELS for b in check.PARTS[part]]
    expected = {(t, b, c) for t in TASKS for b in blocks for c in CAPS}
    require(len(keys) == len(rows) and keys.keys() == expected, "invalid schedule")
    for part in PANELS:
        panel = [keys[t, b, c] for t in TASKS for b in check.PARTS[part] for c in CAPS]
        pairs, starts, error = check.audit(panel, check.PARTS[part])
        print(part, f"{pairs} two-skill rows, {starts} backup starts, err {error:.3g}")
        if raw:
            table(raw / f"{part}.csv", panel, False)
    import_raw = bool(raw and write)
    if import_raw:
        root.mkdir(parents=True, exist_ok=True)
    table(root / "smoke.csv", smoke, import_raw)
    for t in TASKS:
        shard = [keys[t, b, c] for b in blocks for c in CAPS]
        table(root / f"{t}.csv", shard, import_raw)
    files = [root / f"{name}.csv" for name in ("smoke", *TASKS)]
    hashes = [
        {"file": p.name, "sha256": sha256(p.read_bytes()).hexdigest()} for p in files
    ]
    table(root / "checksums.csv", hashes, import_raw)
    return keys


def scored(row):
    """Look up the audited return of the selected policy, never its sample gain."""
    scores = {f"j_{a}": float(row[row[f"{a}_pick"] + "_j"]) for a in check.ARMS}
    empty = "x" * SHAPES[row["task"]]
    return row | scores | {"pair": empty not in (row["o"], row["k"])}


def costs(rows, cap):
    out = {"fits": len(rows), "orders": sum(r["h_pick"] in check.ORDERS for r in rows)}
    for arm in check.ARMS:
        for metric in ("n", "work", "decisions"):
            field = f"{arm}_{metric}"
            out[field] = sum(int(r[field]) for r in rows)
        out[f"{arm}_unused"] = cap * len(rows) - out[f"{arm}_work"]
    for order in check.ORDERS:
        for metric in check.EXTRAS:
            field = f"h_{order}_{metric}"
            out[field] = sum(int(r[field]) for r in rows)
    return out


def opportunities(pairs):
    """After selection, count what a perfect choice of order could add."""
    better = different = 0
    for r in pairs:
        best = max(float(r[a + "_j"]) for a in "uok")
        ok, ko = float(r["ok_j"]), float(r["ko_j"])
        better += max(ok, ko) - best > 1e-10 * (1 + abs(best))
        different += abs(ok - ko) > 1e-10 * (1 + abs(ko))
    return {
        "pairs": len(pairs),
        "better_order": better,
        "different_orders": different,
        "overlap": sum(int(r["both"]) > 0 for r in pairs),
        "conflict": sum(int(r["conflict"]) > 0 for r in pairs),
    }


def changes(key, rows):
    for r in rows:
        if any(orientation(r, b, a) for a, b in CONTRASTS):
            out = key | {"block": r["block"]}
            for a in check.ARMS:
                out[a + "_pick"] = r[a + "_pick"]
                out[a + "_j"] = r["j_" + a]
            for a, b in CONTRASTS:
                out[a + "_minus_" + b] = r["j_" + a] - r["j_" + b]
            yield out


def results(keys):
    summary, contrasts, cases, resources = [], [], [], []
    for part in (*PANELS, "both"):
        panels = PANELS if part == "both" else (part,)
        blocks = [b for p in panels for b in check.PARTS[p]]
        for cap in CAPS:
            index = {"part": part, "cap": cap}
            pairs = []
            for task in TASKS:
                rows = [scored(keys[task, b, cap]) for b in blocks]
                key = index | {"task": task}
                wide = [r for r in rows if r["pair"]]
                pairs.extend(wide)
                means = {a + "_j": fmean(r["j_" + a] for r in rows) for a in check.ARMS}
                summary.append(key | opportunities(wide) | means | costs(rows, cap))
                for a, b in CONTRASTS:
                    stats = counts(rows, b, a)
                    stats["ties"] = len(rows) - stats["wins"] - stats["losses"]
                    contrasts.append(key | {"arm": a, "ref": b} | stats)
                if part != "both":
                    cases.extend(changes(key, rows))
            # Count signs across tasks without pooling their reward scales.
            out = index | costs(pairs, cap)
            for a, b in CONTRASTS:
                signs = [orientation(r, b, a) for r in pairs]
                for label, sign in (("wins", 1), ("ties", 0), ("losses", -1)):
                    out[f"{a}{b}_{label}"] = signs.count(sign)
            resources.append(out)
    return {
        "summary": summary,
        "contrasts": contrasts,
        "changes": cases,
        "costs": resources,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--raw", type=Path, help="compare with unsharded Rust outputs")
    parser.add_argument("--write", action="store_true", help="regenerate tables")
    args = parser.parse_args()
    keys = archive(args.root, args.raw, args.write)
    for name, rows in results(keys).items():
        table(args.root / f"{name}.csv", rows, args.write)
        print(name, len(rows))


if __name__ == "__main__":
    main()
