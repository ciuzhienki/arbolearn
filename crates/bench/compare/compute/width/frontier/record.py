"""Validate paid observations and reconstruct choices on a shared graph."""

import gzip
import hashlib
from collections import Counter, defaultdict
from typing import NamedTuple

from study import (
    BUDGETS,
    CASES,
    FAMILIES,
    PANELS,
    methods,
    plans,
    require,
    table,
    worlds,
)


class Pick(NamedTuple):
    index: int
    action: int
    loss: int
    miss: int
    width: int
    rows: int
    visits: int
    ends: int
    sites: int
    checks: int
    proof: int
    setup: int
    ns: int


class Run(NamedTuple):
    ordinary: Pick
    alternate: Pick
    elapsed: int
    alternate_ns: int


def parse(line, plan, task, index, truth):
    fields = line.split()
    b, name = plan
    require(fields[:3] == ["D", str(b), name] and len(fields) == 17, "decision order")
    action, alt = map(int, fields[3:5])
    mask = int(fields[5], 16)
    (
        visits,
        rows,
        ends,
        slots,
        checks,
        extra,
        proof,
        setup,
        ordinary,
        alternate,
        total,
    ) = map(int, fields[6:])
    require(
        0 <= mask < 1 << 128 and 0 <= action < 128 and 0 <= alt < 128, "action range"
    )
    width = mask.bit_count()
    best = max(truth)
    terminal = (4 if task == "route" else 2) * (rows - ends)
    require(
        0 <= ends <= rows <= b and width <= rows <= visits and slots == 128 + terminal,
        "paid work",
    )
    require(
        proof in {0, 1}
        and min(checks, extra, ordinary, alternate) >= 0
        and 0 < setup <= total - ordinary - alternate,
        "certificate or clock",
    )
    if name == "z":
        require(rows == visits == proof == 0 and action == alt, "unpaid query")
        menu = best
    else:
        require(mask & (1 << action) and mask & (1 << alt), "unopened decision")
        menu = max(t for i, t in enumerate(truth) if mask & (1 << i))
        require(
            rows == b or proof or name.startswith(("n", "l", "play")), "unused work"
        )
    if proof:
        require(
            ends and truth[action] == menu and action == alt, "incorrect certificate"
        )
        if not name.startswith(("e", "f", "m", "g")):
            require(menu == best, "global certificate misses optimum")
    if name.startswith(("n", "l", "play")):
        limit = 2 * b if name.startswith("l") else b
        require(
            rows > 0 and visits <= limit and (proof or visits == limit or rows == b),
            "native budget",
        )
        require(extra == (0 if proof else slots), "missing tree read")
        if name == "play":
            require(proof == checks == 0, "original search stopped by wrapper")
        else:
            require(checks >= rows, "missing guarded branch check")
    else:
        require(
            rows == visits and action == alt and ordinary == alternate == extra == 0,
            "direct readout",
        )
    common = (width, rows, visits, ends, slots)
    raw = Pick(
        index,
        action,
        best - truth[action],
        best - menu,
        *common,
        checks,
        proof,
        setup,
        total - alternate,
    )
    read = Pick(
        index,
        alt,
        best - truth[alt],
        best - menu,
        *common,
        checks + extra,
        proof,
        setup,
        total - ordinary,
    )
    return Run(raw, read, total, alternate)


def panel(folder, name, keys, choices):
    groups = defaultdict(list)
    charges = Counter()
    state = hashlib.sha256()

    def add(line, clocks):
        require(line.endswith(b"\n"), "missing record or final newline")
        head = line.rsplit(b"\t", clocks)[0]
        state.update(head + b"\n")
        return line.decode("ascii")

    with gzip.open(folder / f"{name}.tsv.gz", "rb") as src:
        for case in worlds(name, keys):
            task, cap, index, seed = case
            fields = add(src.readline(), 1).split()
            require(
                fields[:2] == ["W", str(seed)] and len(fields) == 131, "world order"
            )
            truth = list(map(int, fields[2:-1]))
            bound = (7 if task == "route" else 13) * cap
            require(min(truth) > -bound and max(truth) < 65536, "label range")
            require(int(fields[-1]) > 0, "invalid label timing")
            charges["labels_ns"] += int(fields[-1])
            charges["oracle"] += 43648 if task == "route" else 32640
            runs = {}
            for key in plans(name, case, choices):
                result = parse(add(src.readline(), 4), key, task, index, truth)
                runs[key] = result
                r = result.ordinary
                charges.update(
                    initial=1,
                    rows=r.rows,
                    visits=r.visits,
                    slots=r.sites,
                    checks=result.alternate.checks,
                    elapsed=result.elapsed,
                    setup=r.setup,
                )
            for b in BUDGETS:
                cell = task, cap, b
                if name in ("dev", "validation"):
                    for family, grid in FAMILIES.items():
                        options = grid if name == "dev" else choices[*cell, family]
                        for code in options:
                            groups[*cell, family, code].append(
                                runs[b, code][family == "Read"]
                            )
                else:
                    for method, code in methods(*cell, choices).items():
                        result = runs[b, code]
                        groups[*cell, method].append(result[method == "Read"])
                        if method in ("Native", "Read", "Play"):
                            groups[*cell, method + "Other"].append(
                                result[method != "Read"]
                            )
        require(not src.read(1), "extra observation")
    return groups, charges, state.hexdigest()


def select(data, finalists=None):
    out = {}
    lines = []
    for task, c in CASES:
        for b in BUDGETS:
            for family, grid in FAMILIES.items():
                key = task, c, b, family
                configs = grid if finalists is None else finalists[key]
                scores = []
                for code in configs:
                    records = data[*key, code]
                    require(
                        len(records)
                        == PANELS["dev" if finalists is None else "validation"],
                        "training pool size",
                    )
                    scores.append(
                        (
                            sum(r.loss for r in records),
                            sum(r.rows for r in records),
                            code,
                        )
                    )
                ranking = [code for _, _, code in sorted(scores)]
                out[key] = ranking[:2] if finalists is None else ranking[0]
                for loss, calls, code in sorted(scores):
                    lines.append(
                        (
                            *key,
                            code,
                            loss / (len(records) * c),
                            calls,
                            ranking.index(code) + 1,
                        )
                    )
    return out, table("task cap b family code regret queries rank", lines)


def chosen(winners):
    return table("task cap b family code", [(*k, v) for k, v in winners.items()])
