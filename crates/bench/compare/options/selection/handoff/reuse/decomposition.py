"""Audit the two shared schedules and separate sample count from candidate choice."""

import argparse
import csv
import io
import math
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import fmean

from bench.compare.options.selection.handoff.check import self_check
from bench.compare.options.selection.handoff.report import PANELS, TASKS
from bench.compare.options.selection.handoff.reuse.report import FIT, exact
from bench.compare.options.selection.report import GAMMA, LIMIT, require
from bench.compare.options.selection.work import CAPS, counts, orientation, table

PARTS = {
    "smoke": range(1600, 1601),
    "first": range(1601, 1665),
    "second": range(1665, 1729),
}
ARMS = ("u", "o", "k", "ok", "ko")
TERMS = (("sample", "c", "short"), ("candidate", "short", "h"), ("total", "c", "h"))
WORK = ("n", "spent", "calls")
H_FIELDS = ["h_" + k for k in (*WORK, "base", *ARMS[1:], "rank", "pick")]
H_FIELDS += ["short_rank", "short_pick"]
FIELDS = [
    "task",
    "block",
    *FIT,
    "cap",
    *["c_" + k for k in (*WORK, "base", "o", "k", "rank", "pick")],
    *H_FIELDS,
]


def read(path):
    with path.open(newline="") as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == FIELDS, f"{path} columns")
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), "column count")
    return rows


def scores(row, mode, live):
    source = "h" if mode == "short" else mode
    legal = live | {"u"}
    if mode == "h":
        legal |= {"ok", "ko"}
    gains = {"u": 0.0}
    for arm in ARMS[1:] if mode == "h" else ARMS[1:3]:
        x = float(row[source + "_" + arm])
        require(math.isfinite(x), "nonfinite gain")
        if arm in legal:
            gains[arm] = x
        else:
            require(x == 0, "absent skill gain")
    # Sorting is stable. In particular, both signs of zero tie with U.
    rank = sorted(gains, key=gains.get, reverse=True)
    require("|".join(rank) == row[mode + "_rank"], f"{mode} ranking")
    require(rank[0] == row[mode + "_pick"], f"{mode} winner")
    return gains


def schedule(rows, mode, live, observations):
    size = 5 if mode == "h" else len(live) + 1
    reserve = LIMIT * size if size > 1 else 0
    last = (0, 0, 0)
    for r in rows:
        cap = int(r["cap"])
        gains = scores(r, mode, live)
        bill = tuple(int(r[mode + "_" + k]) for k in WORK)
        n, spent, _ = bill
        base = r[mode + "_base"]
        if not reserve:
            require(bill == last and not base, "empty fit")
            continue
        require(0 <= cap - spent < reserve, "budget")
        require(cap // reserve <= n, "too few rounds")
        dn, ds, dc = [b - a for a, b in zip(last, bill, strict=True)]
        # Each round needs a primitive decision for U and at most LIMIT steps per other arm.
        require(dn <= dc <= ds <= dn * reserve, "prefix bill")
        require(ds - dc <= (LIMIT - 1) * min(dc - dn, dn * (size - 1)), "duration")
        require(dn > 0 and last[1] + dn - 1 <= cap - reserve, "round reservation")
        last = bill
        require(base and math.isfinite(float(base)), "baseline")
        for arm, gain in gains.items():
            column = observations.setdefault(arm, {})
            value = (float(base), gain)
            require(column.setdefault(n, value) == value, "same prefix")
        if mode == "h":
            scores(r, "short", live)
            masked = [a for a in r["h_rank"].split("|") if a in {"u", "o", "k"}]
            require("|".join(masked) == r["short_rank"], "masked order")


def prefixes(task, observations):
    """Reject impossible mean returns between any consecutive recorded prefixes."""
    horizon = sum(GAMMA**i for i in range(LIMIT))
    low, high = (0, horizon if task == "harvest" else 1)
    if task.endswith("cliff"):
        low, high = -100 * horizon, -1
    for seen in observations.values():
        totals = [(0, 0.0)] + sorted(
            (n, n * (u + gain)) for n, (u, gain) in seen.items()
        )
        for (m, a), (n, b) in pairwise(totals):
            mean = (b - a) / (n - m)
            require(low - 1e-8 <= mean <= high + 1e-8, "prefix return")


def audit(rows, blocks):
    keys = {(r["task"], int(r["block"]), int(r["cap"])): r for r in rows}
    require(len(rows) == len(keys), "duplicate row")
    order = [(t, b, cap) for t in TASKS for b in blocks for cap in CAPS]
    require(list(keys) == order, "panel schedule")
    error = 0.0
    for task in TASKS:
        for block in blocks:
            pair = [keys[task, block, cap] for cap in CAPS]
            require(all(r[k] == pair[0][k] for r in pair for k in FIT), "fit changed")
            live, err = exact(pair[0])
            error = max(error, err)
            observed = {}
            schedule(pair, "c", live, observed)
            if len(live) == 2:
                schedule(pair, "h", live, observed)
            else:
                require(not any(r[k] for r in pair for k in H_FIELDS), "unexpected H")
            prefixes(task, observed)
    return keys, error


def original(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def archive(root, raw, write):
    """Store each row once. The task shards reproduce the original panel files."""
    self_check()
    files = {t: root / f"{t}.csv" for t in (*TASKS, "smoke")}
    source = {p: raw / f"decomp-{p}.csv" for p in PARTS} if raw else files
    smoke = read(source["smoke"])
    _, smoke_error = audit(smoke, PARTS["smoke"])
    rows = [r for part, path in source.items() if part != "smoke" for r in read(path)]
    blocks = [b for p in PANELS for b in PARTS[p]]
    if raw:
        rows.sort(
            key=lambda r: (TASKS.index(r["task"]), int(r["block"]), int(r["cap"]))
        )
    keys, error = audit(rows, blocks)
    print(len(keys), "cases, maximum error", error, "smoke", smoke_error)
    manifest = []
    for part, group in PARTS.items():
        panel = (
            smoke if part == "smoke" else [r for r in rows if int(r["block"]) in group]
        )
        data = original(panel)
        if raw:
            require(data == source[part].read_bytes(), f"{part} panel mismatch")
        manifest.append(
            {
                "kind": "raw",
                "file": f"decomp-{part}.csv",
                "sha256": sha256(data).hexdigest(),
            }
        )
    importing = bool(write and raw)
    if importing:
        root.mkdir(parents=True, exist_ok=True)
    table(files["smoke"], smoke, importing)
    for task in TASKS:
        table(files[task], [r for r in rows if r["task"] == task], importing)
    manifest.extend(
        {
            "kind": "archive",
            "file": path.name,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        for path in files.values()
    )
    table(root / "checksums.csv", manifest, importing)
    return keys


def score(row):
    """Look up frozen policy values and repeat with a numerical tie tolerance."""
    out = row.copy()
    for mode in ("c", "short", "h"):
        gains = scores(row, mode, {"o", "k"})
        top = max(gains.values())
        tolerance = 1e-12 * (1.0 + abs(top))
        close = next(a for a, x in gains.items() if top - x <= tolerance)
        out["j_" + mode] = float(row[row[mode + "_pick"] + "_j"])
        out["near_" + mode] = close
        out["j_near_" + mode] = float(row[close + "_j"])
    for name, left, right in TERMS:
        out[name] = out["j_" + right] - out["j_" + left]
    require(
        math.isclose(
            out["sample"] + out["candidate"], out["total"], abs_tol=1e-12, rel_tol=1e-12
        ),
        "decomposition",
    )
    return out


def contrast(index, rows, term, left, right):
    stats = counts(rows, left, right)
    n = len(rows)
    deltas = [r[term] for r in rows]
    total = math.fsum(deltas)
    close = [r["j_near_" + right] - r["j_near_" + left] for r in rows]
    return (
        index
        | {"term": term, "fits": n}
        | stats
        | {
            "ties": n - stats["wins"] - stats["losses"],
            "omit_min": (total - max(deltas)) / (n - 1) if n > 1 else "",
            "omit_max": (total - min(deltas)) / (n - 1) if n > 1 else "",
            "near_delta": fmean(close),
            "near_changed": sum(
                any(r["near_" + k] != r[k + "_pick"] for k in (left, right))
                for r in rows
            ),
        }
    )


def summary(index, full, rows):
    item = index | {"fits": len(full), "paired": len(rows)}
    for key in WORK:
        for mode in ("c", "h"):
            field = mode + "_" + key
            item[field] = sum(int(r[field]) for r in rows)
    diffs = [int(r["h_n"]) - int(r["c_n"]) for r in rows]
    item.update(
        h_fewer=sum(d < 0 for d in diffs),
        h_equal=diffs.count(0),
        h_more=sum(d > 0 for d in diffs),
        short_changed=sum(r["short_pick"] != r["c_pick"] for r in rows),
        new_picked=sum(r["h_pick"] in ("ok", "ko") for r in rows),
    )
    for term, left, right in TERMS:
        signs = [orientation(r, left, right) for r in rows]
        for sign, field in [(1, "wins"), (0, "ties"), (-1, "losses")]:
            item[term + "_" + field] = signs.count(sign)
    return item


def results(keys):
    costs, contrasts, failures = [], [], []
    for part in (*PANELS, "both"):
        blocks = [b for p in PANELS if part in (p, "both") for b in PARTS[p]]
        for cap in CAPS:
            for task in (*TASKS, "all"):
                index = {"part": part, "cap": cap, "task": task}
                full = [
                    keys[t, b, cap] for t in TASKS if task in (t, "all") for b in blocks
                ]
                rows = [score(r) for r in full if r["h_pick"]]
                costs.append(summary(index, full, rows))
                if not rows or task == "all":
                    continue
                contrasts.extend(contrast(index, rows, *term) for term in TERMS)
                if part == "both":
                    continue
                for row in rows:
                    if any(orientation(row, a, b) < 0 for _, a, b in TERMS):
                        fields = (
                            "block",
                            "c_n",
                            "h_n",
                            "c_pick",
                            "short_pick",
                            "h_pick",
                            "sample",
                            "candidate",
                            "total",
                        )
                        failures.append(index | {k: row[k] for k in fields})
    return {"summary": costs, "contrasts": contrasts, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--raw", type=Path, help="directory of decomp-{smoke,first,second}.csv"
    )
    parser.add_argument(
        "--write", action="store_true", help="rebuild tables and import any raw panels"
    )
    args = parser.parse_args()
    keys = archive(args.root, args.raw, args.write)
    for name, rows in results(keys).items():
        table(args.root / f"{name}.csv", rows, args.write)
        print(name, len(rows))


if __name__ == "__main__":
    main()
