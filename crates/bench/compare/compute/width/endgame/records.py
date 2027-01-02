"""Generate independent positions and validate all trajectories and labels."""

import gzip
import itertools
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
sys.path[:0] = [str(WIDTH), str(WIDTH / "benefit")]

from plan import POOL, digest, require

BUDGETS = (32, 64)
CAPS = (2, 4, 6, 16)
PANELS = {
    "dev": (128, (8,)),
    "validation": (128, (8,)),
    "blind-a": (2048, (9, 10)),
    "blind-b": (2048, (9, 10)),
}


def jobs(salt, layout, modes):
    count, sizes = layout
    for e in sizes:
        for i in range(count * POOL):
            key = f"endgame:{salt}:{e}:{i}"
            line, search, leaf, rank = (
                int(digest(f"{key}:{j}".encode())[:16], 16) for j in range(4)
            )
            yield (e, line, search, leaf, *modes), rank


def collect(work, path, tasks, workers):
    require(1 <= workers <= 3, "worker count")
    rows = ["\t".join(map(str, job)) + "\n" for job, _ in tasks]

    def run(i):
        n = len(rows)
        data = "".join(rows[n * i // workers : n * (i + 1) // workers])
        return subprocess.check_output([work / "endgame"], input=data.encode())

    with (
        ThreadPoolExecutor(workers) as pool,
        path.open("xb") as file,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=file, mtime=0, compresslevel=3
        ) as out,
    ):
        for result in pool.map(run, range(workers)):
            out.write(result)


@dataclass(frozen=True)
class Readout:
    action: int
    visits: int
    rows: int
    plies: int
    ns: int
    solved: bool
    tried: int
    values: tuple


@dataclass
class Game:
    truth: dict
    rank: int
    samples: dict

    def native(self, budget, cap):
        return self.samples[budget, cap if cap < len(self.truth) else 16, budget]


def schedule(b, mode, legal):
    if mode:
        yield 0, (b // 4, b // 2, b, 3 * b // 2)
    yield 16, (b,)
    for cap in CAPS[:-1]:
        if cap < legal and (mode <= 1 or cap == mode):
            yield cap, (b,)


def trace(lines, b, cap, targets, truth, empty, cost):
    last = None
    counts = [0] * len(truth)
    for target in targets:
        if last is not None and last.solved:
            yield target, last
            continue
        tag, budget, width, at, stop, v, r, p, a, t, *edges = next(lines).split()
        require(
            tag == "D" and (int(budget), int(width), int(at)) == (b, cap, target),
            "schedule",
        )
        v, r, p, a, t = map(int, (v, r, p, a, t))
        solved = stop == "S"
        require(
            (solved and 0 < v <= target and truth[a] == max(truth.values()))
            or (v == target and stop == ("B" if target == targets[-1] else "P")),
            "stop or proof",
        )
        require(
            a in truth and 1 <= r <= v + 1 and r <= p <= r * (2 * empty + 2) and t >= 0,
            "work",
        )
        if last:
            require(
                0 <= r - last.rows <= v - last.visits
                and r - last.rows
                <= p - last.plies
                <= (r - last.rows) * (2 * empty + 2),
                "noncumulative work",
            )
        values = []
        for i, (mv, edge) in enumerate(zip(truth, edges, strict=True)):
            action, visits, *q = map(int, edge.split(":"))
            require(action == mv and counts[i] <= visits, "move order or count")
            counts[i] = visits
            if q:
                require(
                    cap == 0
                    and target == b // 2
                    and visits > 0
                    and len(q) == 1
                    and abs(q[0]) <= 10**6,
                    "unexpected value",
                )
                values.extend(q)
        require(sum(counts) == v and (not cap or not any(counts[cap:])), "root visits")
        last = Readout(
            a,
            v,
            r,
            p,
            t + (last.ns if last else 0),
            solved,
            sum(x > 0 for x in counts),
            tuple(values),
        )
        yield target, last
    cost.update(
        searches=1,
        visits=last.visits,
        rows=last.rows,
        plies=last.plies,
        search_ns=last.ns,
    )


def verify(oracle, queries, expected):
    data = "".join(queries).encode()
    actual = subprocess.check_output([oracle], input=data).decode().splitlines()
    for line, row in zip(actual, expected, strict=True):
        i, own, opp, length, labels = line.split("\t")
        require(
            (int(i), int(own, 16), int(opp, 16), int(length), labels) == row,
            "independent labels",
        )


def games(path, tasks, oracle, seen, costs):
    queries, expected = [], []
    with gzip.open(path, "rt", encoding="ascii") as file:
        lines = iter(file)
        for i, (job, rank) in enumerate(tasks):
            tag, *fields = next(lines).split()
            require(tag == "R" and tuple(map(int, fields[:6])) == job, "unexpected job")
            path_text, own, opp, draw, solve, *labels = fields[6:]
            board = int(own, 16), int(opp, 16)
            empty = job[0]
            require(
                board not in seen and (board[0] | board[1]).bit_count() == 64 - empty,
                "root",
            )
            seen.add(board)
            truth = dict(tuple(map(int, cell.split(":"))) for cell in labels)
            require(
                len(labels) == len(truth) >= 2 and set(truth.values()) <= {-1, 0, 1},
                "payoffs",
            )
            queries.append(f"{i}\t{path_text}\n")
            expected.append((i, *board, len(path_text.split(",")), ",".join(labels)))
            cost = costs.setdefault(empty, Counter())
            require(min(int(draw), int(solve)) >= 0, "negative time")
            cost.update(games=1, draw_ns=int(draw), solve_ns=int(solve))
            samples = {}
            for b, mode in zip(BUDGETS, job[-2:], strict=True):
                for cap, targets in schedule(b, mode, len(truth)):
                    for at, readout in trace(
                        lines, b, cap, targets, truth, empty, cost
                    ):
                        samples[b, cap, at] = readout
            require(next(lines) == "\n", "missing record boundary")
            yield empty, Game(truth, rank, samples)
        require(next(lines, None) is None, "extra data")
    verify(oracle, queries, expected)


def pools(*args):
    stream = games(*args)
    while batch := tuple(itertools.islice(stream, POOL)):
        empty = batch[0][0]
        require(len(batch) == POOL and all(e == empty for e, _ in batch), "pool size")
        yield empty, [game for _, game in batch]
