"""Check the complete paired grid before summarizing per-seed latency ratios."""
# usage: python3 -BS report.py PANEL PATH [--other PATH] | python3 -BS report.py PANEL --seeds FILE

import argparse
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

DESIGN = {
    "short": (32, 16384, 12),
    "menu": (256, 16384, 12),
    "large": (4096, 16384, 8),
    "peak": (4096, 16384, 16),
    "wide": (255, 16384, 8),
    "buffer": (65536, 16384, 2),
    "few": (256, 4, 4096),
    "few_large": (4096, 4, 4096),
    "equal": (256, 256, 128),
    "equal_large": (4096, 4096, 8),
    "floor": (4096, 16384, 12),
    "sharp": (256, 4, 128),
}
PRIMARY = tuple(DESIGN)[:5]
PINS = {
    "validation": "78fc8d9e0a883e82d1f952848d49dbeee9e2909517210fc4e4422cd7ca597a02",
    "a": "ffcdf8eb941e35daf862072e7124c30501db022c720f1b0d8389d4c9724a9cc3",
    "b": "95ca94208f367729d2e0026bf6e1c4127b6966ef9e7fc7418021d526fc03ec54",
}
SIZES = {"development": 4, "validation": 12, "a": 40, "b": 40}
ARMS = ("base", "both")
DEV = (*ARMS, "plan", "finish", "array")
FIELDS = ("setup", "plan", "score", "finish", "block")


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def seeds(path, panel, fresh):
    data = path.read_bytes()
    require(len(data) == 32, "key length")
    require(fresh or hashlib.sha256(data).hexdigest() == PINS[panel], "seed commitment")
    for i in range(SIZES[panel]):
        digest = hashlib.sha256(data + i.to_bytes(4, "little")).digest()
        print(int.from_bytes(digest[:8], "little"))


def read(path, panel):
    dev = panel == "development"
    arms = DEV if dev else ARMS
    blocks = 2 if dev else 4
    lines = iter(path.read_text().splitlines())
    rows = {}
    proof = {}
    for i in range(SIZES[panel]):
        for j, (case, (n, k, calls)) in enumerate(DESIGN.items()):
            offset = (i + j) % len(arms)
            order = arms[offset:] + arms[:offset]
            for b in range(blocks + 1):
                if b:
                    order = order[::-1]
                for arm in order:
                    row = next(lines, "").split()
                    require(len(row) == 14, "missing or malformed row")
                    expect = [str(i), case, str(n), str(k), str(calls)]
                    require(
                        row[:5] == expect and row[7:9] == [str(b), arm], "wrong order"
                    )
                    d, stamp = map(int, row[5:7])
                    require(
                        calls <= d <= n * calls and 0 <= stamp < 1 << 64,
                        "out of bounds",
                    )
                    key = i, case
                    require(
                        proof.setdefault(key, (d, stamp)) == (d, stamp), "changed draw"
                    )
                    times = tuple(map(int, row[9:]))
                    require(min(times) >= 0 and times[-1] > 0, "bad clock")
                    if b:
                        rows[i, case, arm, b] = times
    require(next(lines, None) is None, "extra row")
    return proof, rows, arms, blocks


def report(panel, path, other=None):
    proof, rows, arms, blocks = read(path, panel)
    if other:
        require(read(other, panel)[0] == proof, "results changed on another host")
    cells = defaultdict(dict)
    units = range(SIZES[panel])
    for i in units:
        for case in DESIGN:
            for arm in arms:
                pairs = [rows[i, case, arm, b] for b in range(1, blocks + 1)]
                base = [rows[i, case, "base", b] for b in range(1, blocks + 1)]
                local = tuple(median(c) for c in zip(*pairs, strict=True))
                ratios = tuple(
                    median(x[j] / y[j] for x, y in zip(pairs, base, strict=True))
                    for j in (1, 3, 4)
                )
                cells[arm, case][i] = local + ratios
    print(panel, len(proof), len(rows), hashlib.sha256(path.read_bytes()).hexdigest())
    print(
        "arm case setup_us plan_us score_us finish_us whole_us plan_ratio finish_ratio whole_ratio p95 max over110"
    )
    passed = True
    for arm in arms:
        for case, (_, _, calls) in DESIGN.items():
            points = list(cells[arm, case].values())
            center = [median(vals) for vals in zip(*points, strict=True)]
            costs = [center[0] / 1000] + [x / calls / 1000 for x in center[1:5]]
            ratios = sorted(p[-1] for p in points)
            tail = [ratios[math.ceil(0.95 * len(ratios)) - 1], ratios[-1]]
            print(
                arm,
                case,
                *[round(x, 5) for x in (*costs, *center[5:], *tail)],
                sum(x > 1.10 for x in ratios),
            )
            if arm == "both" and case not in PRIMARY:
                baseline = median(v[4] for v in cells["base", case].values()) / calls
                if baseline >= 10000 and center[-1] > 1.15:
                    passed = False
        primary = sorted(
            geometric_mean(cells[arm, c][i][-1] for c in PRIMARY) for i in units
        )
        gate = primary[27] if len(primary) == 40 else median(primary)
        print("primary", arm, median(primary), gate, primary[-1])
        if arm == "both" and gate >= 0.90:
            passed = False
    print("minimum paired clock ns", min(x[-1] for x in rows.values()))
    if panel != "development":
        print("timing passes", passed)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=SIZES)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--other", type=Path)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.seeds:
        require(args.path is None and args.panel in PINS, "choose a registered panel")
        seeds(args.seeds, args.panel, args.fresh)
    else:
        require(args.path is not None and not args.fresh, "provide records")
        report(args.panel, args.path, args.other)


if __name__ == "__main__":
    main()
