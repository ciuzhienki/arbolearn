"""Construct paired trials and check the paid work of the Othello panels."""

import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent))
from oracle import Stream

sys.path.pop(0)

TRAIN = ("dev", "validation")
TEST = ("blind-a", "blind-b")
CELLS = tuple((p, b) for p in (0, 1) for b in (32, 128))
RULES = "TRUVPQG"
GRID = tuple(f"{r}{k}" for r in RULES for k in (16, 0, 2, 4, 8, 32, "a"))
SHORT = 512
FULL = 4096


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def table(header, rows):
    def fmt(x):
        if isinstance(x, bool):
            return str(int(x))
        if isinstance(x, float):
            return f"{x:.9g}"
        return str(x)

    data = [header.split(), *rows]
    require(all(len(r) == len(data[0]) for r in data), "table columns")
    return "".join("\t".join(map(fmt, row)) + "\n" for row in data)


def salts(path, panels):
    if path.is_dir():
        keys = {p: (path / f"{p}.txt").read_text() for p in panels}
    else:
        keys = json.loads(path.read_text())
    commitments = json.loads((HERE / "commitments.json").read_text())
    require(
        len(set(keys.values())) == len(keys) and set(keys) >= set(panels),
        "missing salt",
    )
    require(
        all(digest(v.encode("ascii")) == commitments[k] for k, v in keys.items()),
        "salt mismatch",
    )
    return keys


def seeds(panel, key, i):
    return tuple(
        int(digest(f"defaults:v1:{panel}:{key}:{i}:{j}".encode())[:16], 16)
        for j in range(4)
    )


def effective(name, n, b):
    width = name[1:]
    k = (8 if b == 32 else 25) if width == "a" else int(width)
    return name[0] + str(16 if k >= n else k)


def deck(n, seed, tail):
    items = []
    for p in (0, 1):
        if not tail:
            items.append((p, 0, "Z"))
        for b in (32, 128):
            items.append((p, b, "F"))
            subset = {effective(code, n, b) for code in tail[p, b]} if tail else set()
            for code in GRID:
                if code == effective(code, n, b) and (not tail or code in subset):
                    items.append((p, b, code))
    Stream(seed).shuffle(items)
    return items


def jobs(p, key, tail):
    size = FULL if tail else SHORT
    for i in range(size):
        parts = list(map(str, seeds(p, key, i)))
        if i >= SHORT:
            parts.extend(",".join(tail[cell]) for cell in CELLS)
        yield " ".join(parts)


class Play(NamedTuple):
    action: int
    value: int
    covered: int
    width: int
    visits: int
    solved: int
    rows: int
    steps: int
    extra: int
    menu_ns: int
    ns: int
    unvisited: int = 0


class Board(NamedTuple):
    index: int
    own: int
    other: int
    labels: dict
    decisions: dict

    def play(self, cell, name):
        p, b = cell
        if name == "Z":
            return self.decisions[p, 0, name]
        code = effective(name, len(self.labels), b) if name != "F" else name
        return self.decisions[p, b, code]


def decision(line, run, labels):
    f = line.split()
    p, b, name = run
    require(len(f) == 13 and f[:4] == ["D", str(p), str(b), name], "trial order")
    action = int(f[4])
    mask = int(f[5], 16)
    visits, solved, rows, steps, extra, menu, ns = map(int, f[6:])
    legal = sum(1 << a for a in labels)
    require(mask >= 0 and mask & ~legal == 0 and action in labels, "illegal choice")
    require(
        0 <= visits <= b and solved in (0, 1) and 1 <= rows <= visits + 1,
        "visit accounting",
    )
    require(visits == b or solved, "unsolved early exit")
    require(0 <= steps <= 24 * rows and 0 <= menu <= ns and ns > 0, "steps or clocks")
    require(
        (p == 0 and extra == 0) or (p == 1 and len(labels) <= extra <= 11 * rows),
        "lookahead",
    )
    best = max(labels.values())
    require(not solved or labels[action] == best, "invalid proof")
    if name == "Z":
        require(not (solved or mask or visits or steps) and rows == 1, "zero")
    elif name == "F":
        require(mask == legal and solved == 0 and rows == b + 1 and steps >= b, "flat")
    else:
        require(0 < mask.bit_count() <= visits, "coverage")
    covered = max((v for a, v in labels.items() if mask & (1 << a)), default=best)
    return Play(
        action,
        labels[action],
        covered,
        mask.bit_count(),
        visits,
        solved,
        rows,
        steps,
        extra,
        menu,
        ns,
        int(name != "Z" and not mask & (1 << action)),
    )


def grade(oracle, checks):
    data = "".join(f"{i}\t{path}\n" for i, path, *_ in checks)
    text = subprocess.check_output([oracle], input=data, text=True)
    for line, case in zip(text.splitlines(), checks, strict=True):
        i, path, a, b, labels = case
        j, x, y, ply, values = line.split()
        require(
            (int(j), int(x, 16), int(y, 16), int(ply), values)
            == (i, a, b, len(path.split(",")), labels),
            "independent solver mismatch",
        )


def panel(folder, p, key, tail=None, oracle=None, partial=False):
    n = FULL if tail else SHORT
    if partial:
        n = 32
    boards = []
    checks = []
    costs = Counter()
    state = hashlib.sha256()
    prefix = None

    def take(src):
        raw = src.readline()
        require(raw.endswith(b"\n"), "truncated record")
        head = raw.rsplit(b"\t", 2)[0]
        state.update(head + b"\n")
        return raw.decode("ascii")

    with gzip.open(folder / f"{p}.tsv.gz", "rb") as src:
        for i in range(n):
            line, _, _, order = seeds(p, key, i)
            typ, world, path, a, b, values, draw, solve = take(src).split()
            require(typ == "W" and int(world) == line, "board order")
            a, b = int(a, 16), int(b, 16)
            require(a & b == 0 and (a | b).bit_count() == 53, "invalid board")
            labels = dict(tuple(map(int, k.split(":"))) for k in values.split(","))
            require(
                2 <= len(labels) <= 11
                and all(0 <= x < 64 and v in (-1, 0, 1) for x, v in labels.items()),
                "invalid labels",
            )
            require(min(int(draw), int(solve)) >= 0, "draw or solver clock")
            costs.update(draw=int(draw), solve=int(solve))
            checks.append((i, path, a, b, values))
            moves = {}
            for run in deck(len(labels), order, tail if i >= SHORT else None):
                x = decision(take(src), run, labels)
                moves[run] = x
                model = run[2] not in ("Z", "F")
                costs.update(
                    plans=1,
                    caps=run[1],
                    visits=x.visits,
                    menus=1,
                    rows=x.rows,
                    calls=x.rows if model else 0,
                    steps=x.steps,
                    extra=x.extra,
                    prior=x.menu_ns,
                    time=x.ns,
                )
            boards.append(Board(i, a, b, labels, moves))
            if i == 31:
                prefix = state.hexdigest()
        require(not src.read(1), "extra observation")
    if oracle:
        grade(oracle, checks)
    return boards, costs, state.hexdigest(), prefix
