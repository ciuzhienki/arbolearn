"""Reconstruct each paid decision without reading unseen arm outcomes."""

import gzip
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZES = {"dev": 256, "a": 1024, "b": 1024}
GAMES = ("9", "hex")
BUDGETS = (32, 128)
E = ("E1", "E4", "E16")
U = ("U4", "U14", "U28")
FIXED = ("SH", "T16", "Zero")
UNIT = math.prod(math.lcm(*range(1, n + 1)) for n in range(1, 9))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_json(value):
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def emit(path, payload, create):
    if create:
        with path.open("x") as out:
            out.write(payload)
    else:
        require(path.read_bytes() == payload.encode(), path.name)


def inputs(salts, panel, grid):
    for task in GAMES:
        for i in range(SIZES[panel]):
            key = f"contest.{salts[panel]}.{task}.{i}."

            def seed(tag, key=key):
                return int(sha((key + tag).encode())[:16], 16)

            tape = seed("tape") & ~65535
            args = [seed("draw"), seed("search"), seed("leaf"), tape, seed("ties")]
            order = sorted((f"{m}:{b}" for m in grid for b in BUDGETS), key=seed)
            yield task, i, "\t".join([task, *map(str, args), ",".join(order)])


def check_seeds(salts):
    require(set(salts) == set(SIZES), "wrong panels")
    bases = set()
    for panel in SIZES:
        s = salts[panel]
        require(len(s) == 64 and bytes.fromhex(s).hex() == s, "salt")
        for _, _, row in inputs(salts, panel, ()):
            for word in row.split("\t")[1:6]:
                high = int(word) >> 16
                require(high not in bases and high > 1000, "reused stream")
                bases.add(high)


def allocate(tapes, method, budget):
    """Use exact integer gap comparisons, without the collector's running tracker."""
    k = len(tapes)
    n, totals = [0] * k, [0] * k
    means = [0.0] * k
    hits = Counter()
    leaders = 0

    def take(i):
        require(n[i] < len(tapes[i]), "unpaid pull")
        totals[i] += (ord(tapes[i][n[i]]) - 65) % 3 - 1
        n[i] += 1
        means[i] = totals[i] / n[i]

    if method == "SH":
        active = list(range(k))
        while len(active) > 1:
            size = len(active)
            rounds = math.ceil(math.log2(size))
            stage = max(size, (budget - sum(n)) // rounds)
            for pos in range(stage):
                take(active[pos % size])
            active.sort(key=lambda i: -means[i])
            active = sorted(active[: (size + 1) // 2])
        choice = active[0]
    else:
        amount = int(method[1:])
        for arm in range(k):
            take(arm)
        for time in range(k, budget):
            if method in U:
                log = math.log(time)
                score = [
                    means[a] + amount / 10 * math.sqrt(log / n[a]) for a in range(k)
                ]
                take(score.index(max(score)))
                continue
            require(method in E, "flat method")
            i = means.index(max(means))
            best = None
            for a in range(k):
                if a == i:
                    continue
                gap = 8 * (totals[i] * n[a] - totals[a] * n[i])
                num = (gap + amount * n[i] * n[a]) ** 2
                den = n[a] * (n[a] + n[i])
                if best is None or num * best[1] < den * best[0]:
                    best, j = (num, den), a
            # The first challenger is followed by alternating challenger and leader.
            previous = hits[i, j]
            leader = previous > 0 and previous % 2 == 0
            hits[i, j] += 1
            leaders += leader
            take(i if leader else j)
        choice = means.index(max(means))
    require(n == list(map(len, tapes)) and sum(n) == budget, "unused outcome")
    return choice, leaders


@dataclass
class Decision:
    choice: int
    visits: int
    rows: int
    plies: int
    ns: int
    solved: bool
    leaders: int


@dataclass
class Case:
    panel: str
    task: str
    index: int
    moves: str
    masks: tuple
    drawing: int
    labels: int
    v: dict
    mu: dict
    choices: dict

    def oracle(self):
        label = f"{self.panel}-{self.task}-{self.index}"
        pairs = ",".join(f"{a}:{self.v[a]}" for a in sorted(self.v))
        us, them = self.masks
        ply = self.moves.count(",") + 1
        return (
            f"{label}\t{self.moves}\n",
            f"{label}\t{us:016x}\t{them:016x}\t{ply}\t{pairs}\n",
        )


def decision(line, expected, v, prefixes):
    tag, b, name, a, visits, rows, steps, ns, status, data = line.strip().split("\t")
    require(tag == "D" and expected == f"{name}:{b}", "method or order")
    b, a, visits, rows, steps, ns = map(int, (b, a, visits, rows, steps, ns))
    require(ns >= 0 and a in v, "time or recommendation")
    leaders = 0
    if name == "T16":
        require(
            data == "-" and 1 <= rows <= visits + 1 and rows <= steps <= 20 * rows,
            "tree work",
        )
        require(
            (status == "S" and 0 < visits <= b and v[a] == max(v.values()))
            or (status == "B" and visits == b),
            "tree stop",
        )
    elif name == "Zero":
        require(
            status == "Z"
            and data == "-"
            and a == min(v)
            and visits == rows == steps == 0,
            "zero work",
        )
    else:
        tapes = data.split(",")
        require(status == "F" and visits == b and rows == 0, "flat work")
        require(len(tapes) == len(v), "move count")
        for move, tape in zip(v, tapes, strict=True):
            require(tape and all(65 <= ord(x) < 125 for x in tape), "encoding")
            old = prefixes.get(move, "")
            require(old.startswith(tape) or tape.startswith(old), "inconsistent prefix")
            prefixes[move] = max([old, tape], key=len)
        require(steps == sum((ord(x) - 65) // 3 + 1 for t in tapes for x in t), "moves")
        index, leaders = allocate(tapes, name, b)
        require(list(v)[index] == a, "recommendation")
    return (name, b), Decision(a, visits, rows, steps, ns, status == "S", leaders)


def read(path, salts, panel, methods):
    with gzip.open(path / f"{panel}.tsv.gz", "rt") as lines:
        for task, index, job in inputs(salts, panel, methods):
            header = f"R\t{job}\t"
            row = next(lines)
            require(row.startswith(header), "job or seed")
            moves, us, them, draw, labels, values = (
                row[len(header) :].strip().split("\t")
            )
            masks = int(us, 16), int(them, 16)
            require(not (masks[0] & masks[1]), "overlap")
            v, mu, choices, prefixes = {}, {}, {}, {}
            for label in values.split(","):
                a, result, mean = map(int, label.split(":"))
                require(
                    a not in v and result in (-1, 0, 1) and abs(mean) <= UNIT, "label"
                )
                v[a], mu[a] = result, mean
            require(2 <= len(v) <= 9 and min(int(labels), int(draw)) >= 0, "opening")
            for expected in job.split("\t")[-1].split(","):
                key, choice = decision(next(lines), expected, v, prefixes)
                choices[key] = choice
            yield Case(
                panel, task, index, moves, masks, int(draw), int(labels), v, mu, choices
            )
        require(next(lines, None) is None, "extra row")


def select(path, salts, create):
    scores = Counter()
    dev = list(read(path, salts, "dev", (*FIXED, *E, *U)))
    for root in dev:
        for (method, _), choice in root.choices.items():
            scores[method] += root.mu[choice.choice]
    chosen = [max(pool, key=scores.get) for pool in (E, U)]
    n = len(dev) * len(BUDGETS)
    selection = "method\tdecisions\tmu\tselected\n" + "".join(
        f"{m}\t{n}\t{scores[m] / (n * UNIT):.9f}\t{int(m in chosen)}\n"
        for m in (*FIXED, *E, *U)
    )
    emit(path / "selected.tsv", selection, create)
    frozen = {
        "chosen": chosen,
        "dev": sha(gzip.decompress((path / "dev.tsv.gz").read_bytes())),
        "grid": sha(selection.encode()),
        "seeds": sha(text_json(salts).encode()),
    }
    emit(path / "frozen.json", text_json(frozen), create)
    return dev, (*FIXED, *chosen)
