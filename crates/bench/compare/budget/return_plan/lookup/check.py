"""Recompute the lookup table from compact records or fresh Rust output."""

import csv
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from sys import argv

CASES = (
    "one",
    "two",
    "four",
    "seven",
    "thirteen",
    "shallow",
    "mixed",
    "interior",
    "inactive",
    "terminal",
    "huge",
    "huge_inactive",
)
ARMS = {"O": "old", "N": "new", "C": "control", "S": "suffix"}
ORDERS = ("ONSC", "NCOS", "CSNO", "SOCN")
CALLS = 4096 * 64
ROUNDS = 24
RAW = "case,pair,arm,position,ns,lookups"
PACKED = "case,pair,order,ns0,ns1,ns2,ns3,lookups"
DIGEST = "1569aeb2ddec82a2e1ec586a62afa30ce64db27ad4a1c1e353992aa810ef264a"


def expand(lines):
    """Recover the exact stream printed by the measured binary."""
    rows = csv.reader(lines)
    if next(rows, None) != PACKED.split(","):
        raise ValueError("unexpected archive header")
    yield RAW + "\n"
    for case, pair, order, a, b, c, d, count in rows:
        if order not in ORDERS:
            raise ValueError(f"invalid order {order}")
        for pos, (arm, ns) in enumerate(zip(order, (a, b, c, d))):
            yield f"{case},{pair},{ARMS[arm]},{pos},{ns},{count}\n"


def read(lines):
    source = csv.reader(lines)
    if next(source, None) != RAW.split(","):
        raise ValueError("unexpected timing header")
    rows = list(source)
    if len(rows) != ROUNDS * len(CASES) * 4 or any(len(r) != 6 for r in rows):
        raise ValueError("incomplete or extra timing records")
    data = {case: [] for case in CASES}
    for pair in range(ROUNDS):
        first = pair * len(CASES) * 4
        start = CASES.index(rows[first][0])
        for offset in range(len(CASES)):
            i = (start + offset) % len(CASES)
            times = {}
            for pos, key in enumerate(ORDERS[(pair + i) % 4]):
                case, index, arm, slot, elapsed, work = rows[first + 4 * offset + pos]
                expected = CASES[i], str(pair), ARMS[key], str(pos), str(CALLS)
                if (case, index, arm, slot, work) != expected or int(elapsed) <= 0:
                    raise ValueError(f"invalid timing at {expected}")
                times[key] = int(elapsed)
            data[CASES[i]].append(times)
    return data


def table(data):
    for case, blocks in data.items():
        old = median(b["O"] for b in blocks) / CALLS
        ratios = [
            median(Fraction(b[a], b[z]) for b in blocks)
            for a, z in ("CO", "SO", "NO", "NS")
        ]
        fields = " | ".join(f"{float(x):.3f}" for x in ratios)
        wins = sum(b["N"] < b["O"] for b in blocks)
        worst = max(b["N"] / b["O"] for b in blocks)
        yield f"| `{case}` | {old:.2f} | {fields} | {wins} | {worst:.3f} |"


def archive(folder):
    with (folder / "pairs.csv").open() as stream:
        lines = list(expand(stream))
    if sha256("".join(lines).encode()).hexdigest() != DIGEST:
        raise ValueError("expanded timings differ from the original run")
    report = list(table(read(lines)))
    text = (folder / "README.md").read_text().splitlines()
    if [row for row in text if row.startswith("| `")] != report:
        raise ValueError("published rows differ from the paired medians")
    return report


if __name__ == "__main__":
    path = Path(argv[1])
    if path.is_dir():
        print(*archive(path), sep="\n")
    else:
        with path.open() as stream:
            print(*table(read(stream)), sep="\n")
