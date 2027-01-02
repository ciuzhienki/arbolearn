"""Enumerate complete action strings and independently replay direct schedules."""

import argparse
import gzip
import math
import struct
import subprocess
from pathlib import Path

from study import BLIND, HERE, PANELS, Stream, require, salts, worlds


def draw(task, cap, seed):
    rng = Stream(seed)
    offers = [rng.next() >> 48 for _ in range(128)]
    loads, jobs = [], []
    if task == "queue":
        loads = [rng.next() % cap for _ in range(256)]
        jobs = [1 + rng.next() % (cap // 2) for _ in range(14)]
    return task, cap, rng.next(), offers, loads, jobs


def width(root, code, cap):
    if code in ("d", "b", "p", "q"):
        return len(root)
    k = int(code[1:])
    if code.startswith("g"):
        cutoff = root[0][0] - k * cap // 4
        return min(32, sum(t[0] >= cutoff for t in root))
    if code.startswith("m"):
        masses = []
        total = 0.0
        for item in sorted(root, key=lambda x: x[1]):
            base = math.exp((item[0] - root[0][0]) / cap)
            mass = struct.unpack("<f", struct.pack("<f", base))[0]
            masses.append(mass)
            total += mass
        partial = 0.0
        for j, r in enumerate(root[:32], 1):
            partial += masses[r[1]]
            if 100 * partial >= k * total:
                return j
        return 32
    require(code[0] in "fe", "unknown schedule")
    return k


def direct(case, b, name):
    task, c, key, offers, loads, jobs = case
    depth, loss = (5, 3 * c // 8) if task == "route" else (8, 3 * c // 16)
    price = {"b": 0, "p": loss}.get(name, loss * 2 // 3)
    code = name.removeprefix("r")
    refill = name != code
    work = (
        [sum(min(jobs[i : i + 2]) for i in range(j, 14, 2)) for j in range(0, 16, 2)]
        if jobs
        else [0]
    )

    def offer(path, arm, left, x, y, income):
        remaining = work[7 - left] if jobs else 0
        value = income - max(x, y, (x + y + remaining + 1) // 2)
        return value, arm, path, left, x, y, income

    def starts():
        for j, pay in enumerate(offers):
            x, y = loads[2 * j : 2 * j + 2] if loads else (0, 0)
            yield offer(128 + j, j, depth - 1, x, y, pay)

    root = sorted(starts(), key=lambda a: (-a[0], a[1]))
    if code == "z":
        return root[0][1], 0, 0, 0, 0, 0
    count = width(root, code, c)
    todo = []
    rank = ends = checks = 0
    low = -(10**9)
    complete = low, 0
    opened = 0
    for paid in range(b + 1):
        checks += len(todo)
        candidates = (
            (edge[0] - price * (edge[3] + 1), -i)
            for i, edge in enumerate(todo)
            if edge[0] > complete[0]
        )
        priority, back = max(candidates, default=(low, 0))
        done = priority == low
        eligible = rank < count or (refill and done)
        checks += eligible
        new = root[rank][0] if eligible else low
        if new <= complete[0] and done:
            return -complete[1], opened, paid, ends, checks, 1
        if paid == b:
            estimate = ((e[0] - loss * (e[3] + 1), -e[1]) for e in todo)
            best = max(max(estimate, default=(low, 0)), complete)
            return -best[1], opened, paid, ends, checks, 0
        if code.startswith("e"):
            use_root = paid >= (rank * b + count - 1) // count
        elif code in ("b", "d", "p", "q"):
            use_root = new > priority + price * (depth + (code == "q"))
        else:
            use_root = True
        if new > complete[0] and (done or use_root):
            current = root[rank]
            rank += 1
            opened |= 1 << current[1]
        else:
            expand = -back
            current = todo[expand]
            todo[expand] = todo[-1]
            todo.pop()
        _, arm, path, left, x, y, income = current
        delta = Stream(key ^ path).next() % c
        if not jobs or path < 256:
            income -= delta
        elif path % 2:
            y += delta
        else:
            x += delta
        if not left:
            ends += 1
            complete = max(complete, (income - max(x, y), -arm))
        elif jobs:
            j = 2 * (7 - left)
            todo.append(offer(2 * path, arm, left - 1, x + jobs[j], y, income))
            todo.append(offer(2 * path + 1, arm, left - 1, x, y + jobs[j + 1], income))
        else:
            for j in range(4):
                todo.append(
                    offer(4 * path + j, arm, left - 1, x, y, income - j * c // 8)
                )
    raise ValueError("missing decision")


def inspect(path, panel, keys, grader):
    draws = []
    expected = []
    seen = 0
    with gzip.open(path / f"{panel}.tsv.gz", "rt") as lines:
        w = next(lines).split()
        for task, cap, _, seed in worlds(panel, keys):
            require(w[:2] == ["W", str(seed)], "world identity")
            expected.append(w[2:-1])
            case = draw(task, cap, seed)
            _, _, secret, offers, loads, jobs = case
            draws.append(
                " ".join(map(str, (task, cap, secret, *offers, *loads, *jobs)))
            )
            budgets = set()
            for line in lines:
                w = line.split()
                if w[0] == "W":
                    break
                name = w[2]
                if name.startswith(("n", "l", "play")):
                    continue
                b = int(w[1])
                answer = (
                    int(w[3]),
                    int(w[5], 16),
                    int(w[7]),
                    int(w[8]),
                    int(w[10]),
                    int(w[12]),
                )
                require(
                    answer == direct(case, b, name),
                    f"independent admission in {panel} {seed} {name} {b}",
                )
                if name == "d":
                    require(b not in budgets, "duplicate budget")
                    budgets.add(b)
                seen += 1
            else:
                w = []
            require(
                budgets == ({32, 64} if panel in BLIND else set()), "missing admission"
            )
        require(not w, "unexpected world")
    values = subprocess.check_output([grader], input="\n".join(draws) + "\n", text=True)
    require(
        [row.split() for row in values.splitlines()] == expected, "independent labels"
    )
    return len(draws) * 128, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    args = parser.parse_args()
    keys = salts(args.seeds)
    args.work.mkdir(parents=True, exist_ok=True)
    binary = args.work.resolve() / "grade"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            HERE / "audit.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    for p in PANELS:
        n, m = inspect(args.records, p, keys, binary)
        print(p, n, "values and", m, "direct schedules")


if __name__ == "__main__":
    main()
