"""Check the cost and the decisions made with extra rounds on the parent menu."""

import argparse
import csv
import io
import math
from collections import defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from bench.compare.options.selection.handoff.reuse import decomposition as prior
from bench.compare.options.selection.handoff.reuse.decomposition import (
    ARMS,
    CAPS,
    FIT,
    GAMMA,
    LIMIT,
    PANELS,
    TASKS,
    counts,
    exact,
    orientation,
    require,
    table,
)

HISTORY = (
    Path(__file__).resolve().parents[7]
    / "docs/performance/generalization/option-decomposition"
)
PARTS = {
    "smoke": range(1800, 1801),
    "replay": range(1601, 1729),
    "first": range(1801, 1865),
    "second": range(1865, 1929),
}
COMMON = (*FIT, "cap", "c_n", "c_spent", "c_pick", "h_n", "h_spent", "h_calls")
METHODS = ("extend", "anchor", "stable")
MODES = ("c", "h", "parent", *METHODS)
FIELDS = [
    "task",
    "block",
    "paired",
    *COMMON,
    "tail_n",
    "tail_spent",
    "tail_calls",
    *(a + "_gain" for a in ARMS[1:]),
    *(k + "_pick" for k in MODES[1:]),
    "weakest",
]
STEPS = (("h", "extend"), ("extend", "anchor"), ("anchor", "stable"))
PAIRS = (
    [("c", k) for k in ("h", *METHODS)] + [("h", k) for k in METHODS] + list(STEPS[1:])
)


def read(path):
    with path.open(newline="") as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == FIELDS, f"{path} columns")
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), "column count")
    return rows


def bill(row, mode, available):
    n, spent = (int(row[mode + "_" + k]) for k in ("n", "spent"))
    size = 5 if mode == "h" else 3
    quote = size * LIMIT
    require(0 <= available - spent < quote, f"{mode} budget")
    require(n >= available // quote and n <= spent <= n * quote, "round count")
    require(not n or n - 1 + quote <= available, "round reservation")
    if mode != "c":
        calls = int(row[mode + "_calls"])
        require(n <= calls <= spent, "call count")
        require(
            spent - calls <= (LIMIT - 1) * min(calls - n, n * (size - 1)), "duration"
        )
    return n, spent


def choices(r, old=None):
    cap = int(r["cap"])
    c, cs = bill(r, "c", cap)
    h, hs = bill(r, "h", cap)
    t, ts = bill(r, "tail", cap - hs)
    n = h + t
    require(n <= c and c - t + ts <= cs <= hs + ts + (c - n) * 3 * LIMIT, "C prefix")
    q = {"u": 0.0} | {a: float(r[a + "_gain"]) for a in ARMS[1:]}
    weak = float(r["weakest"])
    require(all(math.isfinite(x) for x in (*q.values(), weak)), "nonfinite score")
    parent = max(ARMS[:3], key=q.get)
    anchor = max(ARMS, key=q.get)
    wide = r["h_pick"]
    require(wide in ARMS and r["c_pick"] in ARMS[:3], "illegal choice")
    require(n != c or r["c_pick"] == parent, "full parent choice")
    require(t or anchor == wide, "unchanged wide choice")
    require(anchor != parent or weak == 0, "unchallenged parent")
    picks = {
        "parent": parent,
        "extend": wide if wide in ARMS[3:] else parent,
        "anchor": anchor,
        "stable": anchor if weak > 0 else parent,
    }
    for mode, pick in picks.items():
        require(r[mode + "_pick"] == pick, f"{mode} decision")
    # A pairwise gain cannot exceed the range of episode returns.
    horizon = sum(GAMMA**i for i in range(LIMIT))
    span = (
        100 * horizon
        if r["task"].endswith("cliff")
        else (horizon if r["task"] == "harvest" else 1)
    )
    limit = span + 1e-9
    require(
        abs(weak) <= limit and max(abs(q[a]) for a in ARMS[:3]) <= limit, "gain range"
    )
    require(all(abs(q[a] - q[a[0]]) <= limit for a in ARMS[3:]), "anchor range")
    require(n * (q[parent] - q[r["c_pick"]]) <= (c - n) * limit + 1e-9, "C winner")

    def interval(a, b):
        # Recover the sum of the wide differences up to the missing tail of the two parents.
        x = h * (q[a] - q[b]) + t * (q[a[0]] - q[b[0]])
        radius = 0 if a[0] == b[0] else t * limit
        return x - radius, x + radius

    require(all(interval(wide, a)[1] >= -1e-9 for a in ARMS), "wide winner")
    lo, hi = interval(anchor, parent)
    require(h * weak <= hi + 1e-9 and lo - (h - 1) * weak <= limit, "weakest margin")
    if old:
        require(all(r[k] == old[k] for k in (*COMMON, "h_pick")), "replay mismatch")
        original = {"u": 0.0} | {a: float(old["h_" + a]) for a in ARMS[1:]}
        for a in ARMS[1:3]:
            require(abs(n * q[a] - h * original[a]) <= t * limit + 1e-9, "tail gain")
            require(
                abs(c * float(old["c_" + a]) - n * q[a]) <= (c - n) * limit + 1e-9,
                "C gain",
            )
        for a in ARMS[3:]:
            delta = original[a] - original[a[0]]
            require(abs(q[a] - q[a[0]] - delta) < 1e-9, "paired correction")
        margin = original[anchor] - original[parent]
        require(
            weak <= margin + 1e-9 and h * margin - (h - 1) * weak <= limit,
            "deletion bound",
        )


def audit(rows, blocks, history):
    groups = [
        (k, list(g))
        for k, g in groupby(rows, key=lambda r: (r["task"], int(r["block"])))
    ]
    require(
        [k for k, _ in groups] == [(t, b) for t in TASKS for b in blocks], "schedule"
    )
    error = 0.0
    for (task, block), pair in groups:
        first = pair[0]
        paired = first["paired"] == "true"
        if block in PARTS["replay"]:
            require(
                paired == bool(history[task, block, CAPS[0]]["h_pick"]),
                "replay eligibility",
            )
        if not paired:
            require(
                len(pair) == 1
                and first["paired"] == "false"
                and not any(first[k] for k in FIELDS[3:]),
                "absent pair",
            )
            continue
        require([r["cap"] for r in pair] == list(map(str, CAPS)), "paired caps")
        require(
            all(r[k] == first[k] for r in pair for k in ("paired", *FIT)), "fit changed"
        )
        live, err = exact(first)
        error = max(error, err)
        require(len(live) == 2, "missing arm")
        for r in pair:
            choices(r, history.get((task, block, int(r["cap"]))))
        for mode, size in (("c", 3), ("h", 5)):
            dn, ds = [
                int(pair[1][mode + "_" + k]) - int(first[mode + "_" + k])
                for k in ("n", "spent")
            ]
            require(0 < dn <= ds <= size * LIMIT * dn, "nested schedules")
            if mode == "h":
                require(
                    dn <= int(pair[1]["h_calls"]) - int(first["h_calls"]) <= ds,
                    "nested calls",
                )
    return error


def archive(root, raw=None, write=False):
    history = prior.archive(HISTORY, None, False)
    files = {name: root / f"{name}.csv" for name in (*TASKS, "smoke")}
    source = {p: raw / f"{p}.csv" for p in PARTS} if raw else files
    records = [r for path in source.values() for r in read(path)]
    panels, manifest = {}, []
    for part, blocks in PARTS.items():
        rows = [r for r in records if int(r["block"]) in blocks]
        error = audit(rows, blocks, history)
        print(part, len(rows), "rows, maximum error", error)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        data = buf.getvalue().encode()
        if raw:
            require(data == source[part].read_bytes(), f"{part} bytes")
        manifest.append(
            {"kind": "raw", "file": f"{part}.csv", "sha256": sha256(data).hexdigest()}
        )
        panels[part] = rows
    require(len(records) == sum(map(len, panels.values())), "unexpected block")
    importing = bool(write and raw)
    if importing:
        root.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        rows = (
            panels["smoke"]
            if name == "smoke"
            else [
                r for p in ("replay", *PANELS) for r in panels[p] if r["task"] == name
            ]
        )
        table(path, rows, importing)
        manifest.append(
            {
                "kind": "archive",
                "file": path.name,
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )
    table(root / "checksums.csv", manifest, importing)
    return panels


def score(row):
    result = row | {"j_" + k: float(row[row[k + "_pick"] + "_j"]) for k in MODES}
    for a, b in STEPS:
        result[b] = result["j_" + b] - result["j_" + a]
    require(
        math.isclose(
            math.fsum(result[k] for k in METHODS),
            result["j_stable"] - result["j_h"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        ),
        "sequential changes",
    )
    return result


def signs(rows, left, right):
    outcomes = [orientation(r, left, right) for r in rows]
    return {
        "changed": sum(r[left + "_pick"] != r[right + "_pick"] for r in rows),
        "wins": outcomes.count(1),
        "ties": outcomes.count(0),
        "losses": outcomes.count(-1),
    }


def compare(index, rows, left, right):
    item = (
        index
        | {"arm": right, "ref": left, "fits": len(rows)}
        | signs(rows, left, right)
    )
    item.update(
        delta="",
        se="",
        p="",
        reverse="",
        worst="",
        block="",
        new_losses="",
        removed_losses="",
        lost_wins="",
    )
    if index["task"] != "all":
        item.update(counts(rows, left, right))
    if left == "h":
        shifts = [(orientation(r, "c", left), orientation(r, "c", right)) for r in rows]
        item.update(
            new_losses=sum(a >= 0 > b for a, b in shifts),
            removed_losses=sum(a < 0 <= b for a, b in shifts),
            lost_wins=sum(a > 0 >= b for a, b in shifts),
        )
    return item


def groups(rows):
    by_case = defaultdict(list)
    for r in rows:
        key = (
            r["h_pick"] in ARMS[3:],
            bool(int(r["tail_n"])),
            int(r["h_n"]) + int(r["tail_n"]) == int(r["c_n"]),
        )
        by_case[key].append(r)
    for (added, tail, full), group in sorted(by_case.items()):
        item = {
            "h_order": int(added),
            "tail": int(tail),
            "matches_c_n": int(full),
            "fits": len(group),
        }
        for a, b in STEPS:
            item.update({b + "_" + k: v for k, v in signs(group, a, b).items()})
        yield item


def results(panels):
    summary, contrasts, conditions, changes = [], [], [], []
    for part in ("replay", *PANELS, "both"):
        parts = PANELS if part == "both" else [part]
        for cap in CAPS:
            index = {"part": part, "cap": cap}
            rows = [score(r) for p in parts for r in panels[p] if r["cap"] == str(cap)]
            costs = {
                k: sum(int(r[k]) for r in rows)
                for k in (
                    "c_n",
                    "c_spent",
                    "h_n",
                    "h_spent",
                    "h_calls",
                    "tail_n",
                    "tail_spent",
                    "tail_calls",
                )
            }
            summary.append(
                index
                | {
                    "fits": len(rows),
                    **costs,
                    "used": sum(int(r["tail_n"]) > 0 for r in rows),
                    "full": sum(
                        int(r["h_n"]) + int(r["tail_n"]) == int(r["c_n"]) for r in rows
                    ),
                    "tiny_pass": sum(0 < float(r["weakest"]) <= 1e-12 for r in rows),
                    "tiny_wins": sum(
                        0 < float(r["weakest"]) <= 1e-12
                        and orientation(r, "parent", "stable") > 0
                        for r in rows
                    ),
                    "tiny_losses": sum(
                        0 < float(r["weakest"]) <= 1e-12
                        and orientation(r, "parent", "stable") < 0
                        for r in rows
                    ),
                }
            )
            conditions.extend(index | item for item in groups(rows))
            for task in (*TASKS, "all"):
                group = [r for r in rows if task in ("all", r["task"])]
                if group:
                    contrasts.extend(
                        compare(index | {"task": task}, group, a, b) for a, b in PAIRS
                    )
            if part == "both":
                continue
            for r in rows:
                if orientation(r, "c", "h") < 0 or any(
                    orientation(r, "h", k) for k in METHODS
                ):
                    fields = (
                        "task",
                        "block",
                        "c_n",
                        "h_n",
                        "tail_n",
                        *(k + "_pick" for k in MODES),
                        "weakest",
                        *METHODS,
                    )
                    changes.append(
                        index
                        | {k: r[k] for k in fields}
                        | {k + "_vs_c": r["j_" + k] - r["j_c"] for k in ("h", *METHODS)}
                    )
    return {
        "summary": summary,
        "contrasts": contrasts,
        "conditions": conditions,
        "changes": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    panels = archive(args.root, args.raw, args.write)
    for name, rows in results(panels).items():
        table(args.root / f"{name}.csv", rows, args.write)
        print(name, len(rows))


if __name__ == "__main__":
    main()
