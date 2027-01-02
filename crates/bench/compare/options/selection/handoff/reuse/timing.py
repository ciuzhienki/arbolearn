"""Verify two fixed validation timing runs and summarize paired menu ratios."""

import argparse
import csv
import gzip
import io
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import fmean, median

from bench.compare.options.selection.handoff.reuse.report import (
    LIMIT,
    TASKS,
    prefix,
    require,
    table,
)

ROUNDS, REPEATS = 32, 6
BLOCKS = range(1257, 1321)
ACTIVE = [t for t in TASKS if not t.startswith("dry-")]
HEADER = "task,block,menu,size,rounds,index,shared_first,steps,paid,decisions,calls,ns,share_ns"
# One line per menu, excluding the repeat index, execution order, and clocks.
WORKLOAD = "d8765e2bc315d9197b63969fb746858e7a4250b448f8457ac14d7fd4d8e36c21"


@dataclass(frozen=True)
class Menu:
    task: str
    block: int
    menu: str
    size: int
    steps: int
    paid: int
    decisions: int
    calls: int
    ns: int
    share_ns: int
    ratio: float
    first: float
    last: float


def sample(rows):
    """Keep one observation per menu. Pair the two clocks before taking medians."""
    task, block, menu, size, rounds = rows[0][:5]
    block, size = int(block), int(size)
    require(task in ACTIVE and block in BLOCKS, "unexpected fit")
    require((menu, size) in (("c", 2), ("c", 3), ("h", 5)), "menu size")
    require(rounds == str(ROUNDS) and len(rows) == REPEATS, "rounds or repeats")
    steps, paid, decisions, calls = map(int, rows[0][7:11])
    prefix((0,) * 5, (ROUNDS, steps, decisions, paid, calls), size)
    # U accounts for at least one one-step decision per round on either path.
    for work, n in ((steps, decisions), (paid, calls)):
        require(
            work - n <= (LIMIT - 1) * min(n - ROUNDS, ROUNDS * (size - 1)), "duration"
        )
    direct = shared = 0
    ratios = []
    for i, r in enumerate(rows):
        require(r[:5] == rows[0][:5] and r[7:11] == rows[0][7:11], "work changed")
        require(r[5] == str(i), "repeat index")
        require(r[6] == ("true" if (block + i) % 2 == 0 else "false"), "order")
        require(r[11].isdigit() and r[12].isdigit(), "nanoseconds")
        a, b = int(r[11]), int(r[12])
        require(0 < a < 2**128 and 0 < b < 2**128, "nanoseconds")
        direct += a
        shared += b
        ratios.append(b / a)
    first = block % 2
    return Menu(
        task,
        block,
        menu,
        size,
        steps,
        paid,
        decisions,
        calls,
        direct,
        shared,
        median(ratios),
        median(ratios[first::2]),
        median(ratios[1 - first :: 2]),
    )


def expanded(c, h):
    """H retains the three logical trajectories of C and adds two orders."""
    steps, decisions = h.steps - c.steps, h.decisions - c.decisions
    paid, calls = h.paid - c.paid, h.calls - c.calls
    require(ROUNDS * 2 <= decisions <= steps <= ROUNDS * 2 * LIMIT, "added paths")
    require(0 <= calls <= paid <= LIMIT * calls, "added shared work")
    require(
        0 <= decisions - calls <= steps - paid <= LIMIT * (decisions - calls),
        "added savings",
    )


def audit(blob):
    reader = csv.reader(io.StringIO(blob.decode("ascii"), newline=""), strict=True)
    require(next(reader, None) == HEADER.split(","), "columns")
    rows = list(reader)
    require(len(rows) == 713 * REPEATS and all(len(r) == 13 for r in rows), "shape")
    menus = {}
    identity = sha256()
    for i in range(0, len(rows), REPEATS):
        r = rows[i]
        identity.update((",".join(r[:5] + r[7:11]) + "\n").encode())
        m = sample(rows[i : i + REPEATS])
        key = m.task, m.block, m.menu
        require(key not in menus, "duplicate menu")
        menus[key] = m
    for task in ACTIVE:
        for b in BLOCKS:
            c, h = (menus.get((task, b, arm)) for arm in "ch")
            require(
                c is not None and (c.size == 3) == (h is not None),
                "missing or extra menu",
            )
            if h:
                expanded(c, h)
    require(identity.hexdigest() == WORKLOAD, "workload changed")
    return menus


def summary(run, label, menus):
    task, menu, size, work = label
    ratios = sorted(m.ratio for m in menus)
    worst = max(menus, key=lambda m: m.ratio)
    out = {
        "run": run,
        "task": task,
        "menu": menu,
        "size": size,
        "work": work,
        "menus": len(menus),
        "faster": sum(x < 1 for x in ratios),
        "ties": ratios.count(1),
        "slower": sum(x > 1 for x in ratios),
        "median": median(ratios),
        "mean": fmean(ratios),
        "p95": ratios[ceil(len(menus) * 0.95) - 1],
        "worst": worst.ratio,
        "worst_task": worst.task,
        "worst_block": worst.block,
        "worst_menu": worst.menu,
        "shared_first": median(m.first for m in menus),
        "shared_last": median(m.last for m in menus),
        "rounds": ROUNDS * len(menus),
        "paths": ROUNDS * sum(m.size for m in menus),
    }
    for name in ("steps", "paid", "decisions", "calls", "ns", "share_ns"):
        out[name] = sum(getattr(m, name) for m in menus)
    out["total_ratio"] = out["share_ns"] / out["ns"]
    return out


def groups(run, menus):
    buckets = defaultdict(list)
    for m in menus.values():
        buckets["all", "all", "all", "all"].append(m)
        buckets["all", m.menu, m.size, "all"].append(m)
        buckets[m.task, m.menu, m.size, "all"].append(m)
        if m.menu == "c":
            buckets["all", "c", "all", "all"].append(m)
        work = "saved" if m.paid < m.steps else "same"
        buckets["all", "all", "all", work].append(m)
    return [summary(run, label, group) for label, group in buckets.items()]


def losses(a, b):
    result = []
    for key, m in a.items():
        other = b[key]
        if max(m.ratio, other.ratio) > 1:
            result.append(
                {
                    "task": m.task,
                    "block": m.block,
                    "menu": m.menu,
                    "size": m.size,
                    "steps": m.steps,
                    "paid": m.paid,
                    "ratio_a": m.ratio,
                    "ratio_b": other.ratio,
                }
            )
    return result


def archive(root, raw=None, write=False):
    files = {run: f"timing-{run}.csv" for run in "ab"}
    paths = {k: root / (name + ".gz") for k, name in files.items()}
    blobs = {
        k: (raw / name).read_bytes() if raw else gzip.decompress(paths[k].read_bytes())
        for k, name in files.items()
    }
    require(blobs["a"] != blobs["b"], "duplicate run")
    runs = {k: audit(blob) for k, blob in blobs.items()}
    importing = bool(raw and write)
    if importing:
        root.mkdir(exist_ok=True, parents=True)
        for k, p in paths.items():
            p.write_bytes(gzip.compress(blobs[k], compresslevel=9, mtime=0))
    if raw:
        for k, p in paths.items():
            require(gzip.decompress(p.read_bytes()) == blobs[k], f"{p} mismatch")
    hashes = [
        {"file": name, "sha256": sha256(blobs[k]).hexdigest()}
        for k, name in files.items()
    ]
    table(root / "checksums.csv", hashes, importing)
    stats = [row for k, data in runs.items() for row in groups(k, data)]
    table(root / "summary.csv", stats, write)
    slower = losses(runs["a"], runs["b"])
    target = root / "slower.csv"
    if slower:
        table(target, slower, write)
    else:
        header = "task,block,menu,size,steps,paid,ratio_a,ratio_b\n"
        if write:
            target.write_text(header)
        require(target.read_text() == header, "unexpected slower cases")
    return stats, slower


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--raw", type=Path, help="directory containing timing-a.csv and timing-b.csv"
    )
    cli.add_argument(
        "--write", action="store_true", help="write summaries and import supplied CSVs"
    )
    args = cli.parse_args()
    rows, slower = archive(args.root, args.raw, args.write)
    for r in rows:
        if r["task"] == "all" and r["work"] == "all":
            print(
                r["run"],
                r["menu"],
                r["size"],
                f"{r['menus']} menus, {r['slower']} slower, "
                f"median {r['median']:.5f}, total {r['total_ratio']:.5f}",
            )
    both = sum(min(r["ratio_a"], r["ratio_b"]) > 1 for r in slower)
    print("slower in either", len(slower), "slower in both", both)


if __name__ == "__main__":
    main()
