"""Seed plans, decision parity, and independent labels for one paired panel."""

import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path[1:1] = [str(HERE.parent / name) for name in ("controls", "defaults")]
import records
from panels import DRAWS, WIDTH, dispatch, oracle, root
from records import digest, grade, require

table = records.table

TASKS = ("game", *WIDTH)
PANELS = ("development", "validation")
READERS = ("Native", "Leader1", "Leader0", "Count", "All1", "All0")
CELLS = ((0, 32), (0, 128), (1, 32), (1, 128))


def keys(path):
    salts = json.loads(path.read_text())
    expected = json.loads((HERE / "commitments.json").read_text())
    require(set(salts) == set(PANELS) and len(set(salts.values())) == 2, "salt names")
    require(
        {k: digest(v.encode("ascii")) for k, v in salts.items()} == expected,
        "salt digest",
    )
    return salts


def jobs(which, salt, count=None):
    groups = (32 if which == PANELS[0] else 64) if count is None else count
    for pool in range(groups):
        for task in TASKS:
            for i in range(8 * pool, 8 * pool + 8) if task == "game" else [pool]:
                domain = f"recommend:v1:{which}:{salt}:{task}:{i}:"
                seeds = tuple(
                    int(digest((domain + str(k)).encode())[:16], 16)
                    for k in range(4 if task == "game" else 1)
                )
                yield task, i, seeds


def check_seeds(salts):
    used = set()
    for p in PANELS:
        for _, _, seeds in jobs(p, salts[p]):
            for n in seeds:
                require(n not in used and not 7000000 <= n < 7000800, "seed collision")
                used.add(n)


class Pick(NamedTuple):
    action: int
    ns: int
    read: int = 0
    tied: bool = False
    near: bool = False


class Tree(NamedTuple):
    reads: tuple
    guard: int
    visits: int
    rows: int
    paid: int
    mask: int
    biggest: int
    solved: int


class Root(NamedTuple):
    task: str
    pool: int
    slot: int
    truth: dict
    trees: dict
    simple: dict


def ranks(rows, scale):
    """Match visits and scores with the original edge order as a stable tie break."""
    most = max(k for _, k, _, _ in rows)
    leaders = [r for r in rows if r[1] == most]
    for group, key in ((leaders, 1), (leaders, 0), (leaders, 2), (rows, 1), (rows, 0)):
        if key == 1:
            # Compare exact binary products before the single IEEE rounding.
            values = [
                float(Fraction(scale) * Fraction(q) + Fraction(math.log(p)))
                for _, _, p, q in group
            ]
            index = 0
            for j in range(1, len(group)):
                if group[j][2] == group[index][2]:
                    better = group[j][3] > group[index][3]
                else:
                    better = values[j] > values[index]
                if better:
                    index = j

            equal = (
                sum(
                    v == values[index]
                    and (r[2] != group[index][2] or r[3] == group[index][3])
                    for v, r in zip(values, group, strict=True)
                )
                > 1
            )
        else:
            values = [q if key == 0 else 0.0 for _, _, _, q in group]
            index = values.index(max(values))
            equal = values.count(values[index]) > 1
        near = not equal and sum(abs(v - values[index]) <= 1e-12 for v in values) > 1
        yield group[index][0], equal, near


def tree(f, truth, order, ledger):
    require(len(f) == 19, "tree fields")
    _, p, b, name = f[:4]
    b = int(b)
    i, r, steps, extra, n, solved = map(int, f[4:10])
    mask = int(f[10], 16)
    guard, tight = f[11].split(":")
    keep = int(guard)
    restricted = int(tight, 16)
    require(
        restricted >= 0
        and restricted & ~sum(1 << a for a in truth) == 0
        and keep == int(bool(solved or restricted)),
        "fallback reason",
    )
    s = float(f[12])
    plan = tuple(map(int, f[14].split(",")))
    audit = int(f[15])
    timers = tuple(map(int, f[16].split(",")))
    build, release = map(int, f[17:])
    require(
        0 < n <= b and (n == b or solved) and 0 <= r <= n and i == 1, "drained visits"
    )
    require(
        keep in (0, 1)
        and solved in (0, 1)
        and solved <= keep
        and math.isfinite(s)
        and s > 0,
        "readout state",
    )
    require(
        len(plan) == len(timers) == 6 and min(build, release, audit, *timers) >= 0,
        "reader counters",
    )
    require(all(a in truth for a in plan), "illegal action")
    if solved:
        require(truth[plan[0]] == max(truth.values()), "bad proof")
    k = min(len(truth), int(name[1:]))
    require(
        mask.bit_count() == k and mask & ~sum(1 << a for a in truth) == 0,
        "candidate support",
    )
    if order:
        require(
            mask == oracle.mask(order[int(p)], k) and steps == extra == 0 and n == b,
            "model support",
        )
    else:
        require(
            0 <= steps <= 24 * (1 + r)
            and (extra == 0 if p == "0" else len(truth) <= extra <= 11 * (1 + r)),
            "game work",
        )
    rows = []
    for fields in f[13].split(","):
        a, c, prob, q = fields.split(":")
        rows.append((int(a), int(c), float(prob), float(q)))
    touched = {a for a, _, _, _ in rows}
    require(
        len(rows) == len(touched)
        and all(
            mask & (1 << a) and c > 0 and 0 < prob <= 1 and math.isfinite(q)
            for a, c, prob, q in rows
        ),
        "edge table",
    )
    require(sum(row[1] for row in rows) == n, "edge visits")
    require(
        all(
            a >= b
            for a, b in zip(
                [x[2] for x in rows], [x[2] for x in rows[1:]], strict=False
            )
        ),
        "prior order",
    )
    if order:
        require(
            [x[0] for x in rows] == [a for a in order[int(p)] if a in touched],
            "edge slots",
        )
    elif int(p) == 0:
        require(all(x[2] == rows[0][2] for x in rows), "uniform menu")
    if keep:
        require(len(set(plan)) == 1, "proof override")
        ties = near = [False] * 6
    else:
        winners, tied, close = zip(*ranks(rows, s), strict=True)
        require(plan == (winners[0], *winners), "recommendation mismatch")
        ties = [tied[0], *tied]
        near = [close[0], *close]
    common = build + release
    picks = tuple(
        Pick(a, common + t, t, tie, approx)
        for a, t, tie, approx in zip(plan, timers, ties, near, strict=True)
    )
    ledger.update(
        trees=1,
        tighter=int(bool(restricted)),
        cap=b,
        visits=n,
        initial=i,
        recurrent=r,
        steps=steps,
        extra=extra,
        search=build,
        release=release,
        read=sum(timers),
        audit=audit,
        solved=solved,
    )
    best = max(c for _, c, _, _ in rows)
    return Tree(
        picks,
        keep,
        n,
        i + r,
        sum(1 << a for a in touched),
        mask,
        sum(c == best for _, c, _, _ in rows),
        solved,
    )


def game_runs():
    runs = []
    for p in (0, 1):
        runs.append((p, 0, "Z"))
        for b in (32, 128):
            runs.extend((p, b, m) for m in ("T16", "Q32", "F"))
            alt = {(1, 32): "Q2", (1, 128): "P4", (0, 128): "U16"}.get((p, b))
            if alt:
                runs.append((p, b, alt))
    return runs


def trials(take, ledger, x, order, model):
    runs = (
        [(p, b, m) for p, b in CELLS for m in ("T16", "Q32")] if model else game_runs()
    )
    if not model and len(x.truth) == 2:
        runs.remove((1, 32, "Q2"))
    order.shuffle(runs)
    for p, b, m in runs:
        f = take()
        require(f[1:4] == [str(p), str(b), m], "shuffled schedule")
        if m in {"F", "Z"}:
            a, steps, extra, ns = map(int, f[4:])
            require(
                f[0] == "B"
                and a in x.truth
                and ns > 0
                and b <= steps <= 24 * b
                and extra == p * len(x.truth),
                "direct game read",
            )
            x.simple[p, b] = Pick(a, ns)
            ledger.update(
                direct_ns=ns,
                direct_steps=steps,
                direct_extra=extra,
                flat=b,
                direct_rows=b + 1,
            )
        else:
            require(f[0] == "D", "tree tag")
            order.shuffle(list(range(6)))
            x.trees[p, b, m] = tree(f, x.truth, model, ledger)
    if not model and len(x.truth) == 2:
        x.trees[1, 32, "Q2"] = x.trees[1, 32, "Q32"]


def panel(folder, which, salt, solver, count=None):
    totals = {task: Counter() for task in TASKS}
    signature = hashlib.sha256()
    decisions = []
    boards = []
    with gzip.open(folder / f"{which}.tsv.gz", "rt", encoding="ascii") as src:

        def take():
            line = src.readline()
            require(line.endswith("\n"), "missing observation")
            f = line.split()
            pure = (
                f[:15]
                if f[0] == "D"
                else f[:7] + f[9:]
                if f[0] == "R"
                else f[:-1]
                if f[0] == "B"
                else f[:-2]
            )
            signature.update(("\t".join(pure) + "\n").encode())
            return f

        for task, index, seeds in jobs(which, salt, count):
            f = take()
            cost = totals[task]
            cost.update(units=1)
            if task == "game":
                w, start, path, a, b, labels, draw, score = f
                require(w == "W" and int(start) == seeds[0], "game order")
                boards.append((index, path, int(a, 16), int(b, 16), labels))
                truth = dict(tuple(map(int, y.split(":"))) for y in labels.split(","))
                require(
                    2 <= len(truth) <= 11 and min(int(draw), int(score)) >= 0,
                    "game header",
                )
                cost.update(prep=int(draw) + int(score), labels=len(truth))
                x = Root(task, index, 0, truth, {}, {})
                trials(take, cost, x, oracle.Stream(seeds[3]), None)
                decisions.append(x)
            else:
                (seed,) = seeds
                draws, fit, prep = map(int, f[3:])
                require(
                    f[:3] == ["P", task, str(seed)]
                    and draws == DRAWS[task]
                    and prep >= fit >= 0,
                    "fit",
                )
                cost.update(draws=draws, prep=prep, fit=fit)
                order = oracle.Stream(seed ^ oracle.WORD)
                expected = (
                    dispatch(seed) if task == "dispatch" else oracle.roots(task, seed)
                )
                for slot, item in enumerate(expected):
                    m = root("\t".join(take()), item)
                    mean, step = m.direct[1], m.direct[3]
                    direct = {
                        "Mean": Pick(mean, m.read_ns),
                        "Step": Pick(step, m.sweep_ns),
                    }
                    x = Root(task, index, slot, dict(enumerate(m.truth)), {}, direct)
                    cost.update(
                        labels=len(m.truth),
                        direct_ns=m.read_ns + m.sweep_ns,
                        direct_rows=1 + WIDTH[task],
                        direct_calls=2,
                    )
                    trials(take, cost, x, order, m.order)
                    decisions.append(x)
        require(not src.read(1), "extra observations")
    grade(solver, boards)
    positions = {(a, b) for _, _, a, b, _ in boards}
    require(len(positions) == len(boards), "repeated board")
    return decisions, totals, signature.hexdigest(), positions
