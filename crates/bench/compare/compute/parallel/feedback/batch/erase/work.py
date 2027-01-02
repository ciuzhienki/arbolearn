"""Make and replay exactly paired requests for the seven opened groups."""
# usage: python3 -BS work.py error|clock LEGACY DIRECTORY

import argparse
import hashlib
import math
import random
import struct
import sys
from pathlib import Path

from input import key, seed
from oracle import require

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coupled" / "learn"))

from jobs import BOUNDS, Stream, menus, plan

METHODS = ("Mean", "Order", "Linear", "Cross", "Roles")
BASE = 1 << 24
ROOTS = 336
TIMES = 12
REPEATS = 128


def inputs(legacy):
    files = sorted(legacy.glob("panel-*.bin"))
    require(len(files) == 7, "historical panels")
    roots = []
    for index, (identity, rows) in enumerate(menus(files)):
        expected = (index // 48, index % 16, index // 16 % 3)
        require(identity == expected, (identity, expected))
        roots.append([(r[1], r[3], r[4]) for r in rows])
    return roots


def stream(kind, material):
    entries = [(i, b) for i in range(ROOTS) for b in BOUNDS]
    if kind == "error":
        for i, b in entries:
            for r in range(REPEATS):
                yield r, 0, i, b, list(range(len(METHODS)))
    else:
        for b in BOUNDS:
            yield TIMES, 0, 0, b, list(range(len(METHODS)))
        for r in range(TIMES):
            order = list(range(len(METHODS)))
            random.Random(seed(material, f"order/{r}")).shuffle(order)
            for direction in (1, -1):
                for i, b in entries[::direction]:
                    yield r, direction, i, b, order[::direction]


def jobs(kind, material):
    for j, (r, d, i, b, methods) in enumerate(stream(kind, material)):
        seeds = [seed(material, f"{k}/{i}/{b}/{r}") for k in ("plan", "roles", "thin")]
        yield r, d, [j, i, b, *seeds, *methods]


def prepare(kind, legacy, folder):
    material = key(folder.parent, kind)
    roots = inputs(legacy)
    folder.mkdir()
    with (folder / "menus").open("xb") as dest:
        for rows in roots:
            dest.write(struct.pack("<Q", len(rows)))
            for line in rows:
                dest.write(struct.pack("<3Q", *line))
    with (folder / "jobs").open("x") as dest:
        for _, _, args in jobs(kind, material):
            print(*args, file=dest)
    for name in ("menus", "jobs"):
        print(name, hashlib.sha256((folder / name).read_bytes()).hexdigest())


def take(f, n, kind="Q"):
    return struct.unpack(f"<{n}{kind}", f.read(8 * n))


def read(kind, folder, legacy, source, *, replan=True):
    roots = inputs(legacy)
    counts = [[c for c, _, _ in row] for row in roots]
    material = key(folder.parent, kind)
    with (folder / "menus").open("rb") as f:
        for row in roots:
            require(take(f, 1) == (len(row),), "width")
            require(all(take(f, 3) == v for v in row), "menu")
        require(not f.read(1), "trailing menus")
    with source.open("rb") as log, (folder / "jobs").open() as commands:
        for r, d, cmd in jobs(kind, material):
            require(list(map(int, next(commands).split())) == cmd, "stream")
            j, i, b, s = cmd[:4]
            identity = take(log, 3)
            n, prep, slice_ns, total = take(log, 4)
            require(identity == (j, i, b) and 0 < n <= len(roots[i]), "record")
            slots = take(log, n)
            require(len(set(slots)) == n and max(slots) < len(roots[i]), "slot IDs")
            if replan:
                paid, _, _ = plan((counts[i], 4, *BOUNDS[b], (), ()), Stream(s))
                require(tuple(paid) == slots, "purchase")
            data = {}
            used = prep + slice_ns
            for name in METHODS:
                t, a, wide = take(log, 3)
                g = take(log, n, "d")
                v = take(log, n, "d")
                require(
                    all(map(math.isfinite, g + v)) and abs(math.fsum(g)) < 1e-10, name
                )
                require(wide in (0, 1) and sum(z != 0 for z in v) <= 3, "thin")
                require(all(x * y >= 0 for x, y in zip(g, v, strict=True)), "sign")
                used += t + a
                data[name] = (t, a, wide, g, v)
            require(used <= total, "timer nesting")
            yield (r, d, i, b), slots, (prep, slice_ns, total), data
        require(not log.read(1) and not commands.read(1), "extra records")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("error", "clock"))
    cli.add_argument("legacy", type=Path)
    cli.add_argument("folder", type=Path)
    opts = cli.parse_args()
    prepare(opts.kind, opts.legacy, opts.folder)
