"""Check the prior scan archive or summarize a fresh run from crates/device/bench/masks."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
HOSTS = ("Arm", "AMD", "Intel")
ARCHIVE = "31582414a19d0ca7d99e26778ffd1beab5d817e3386a9f9f643fbea5989974a7"
INPUTS = "ecdaecdcd65601ea46905e946e22e422175e29d7f6d95a782bccd0c1029ce566"
# Original files and snapshots without the unit tests.
CONTROL = ("e438cda47ffd", "57b5da1f6d41")
SCANS = {
    "97": ("61484da70646", "ced673723847"),
    "98": ("0636f74bc4bc", "b1b1516c21ba"),
    "99": ("d7d18ea3d99f", "c55e66dddedd"),
}
METADATA = [
    "family",
    "name",
    "width",
    "rows",
    "legal",
    "dense",
    "terminal",
    "fingerprint",
]
HEADER = [
    "scan",
    "name",
    "width",
    "p50",
    "faster50",
    "slower50",
    "p95",
    "faster95",
    "slower95",
]
GROUPS = (
    "ttt",
    "othello",
    "dense",
    "first last half gaps",
    "mixed",
    "terminal",
    "zero",
    "tiny",
    "huge",
)
BLOCKS = 16


def verify_log(path, scan):
    log = path.read_text()
    sources = {
        line.split()[1]: line[:12] for line in log.splitlines() if "  src/" in line
    }
    if scan == "live":
        candidate = path.parent / "src" / "candidate.rs"
        expected = (hashlib.sha256(candidate.read_bytes()).hexdigest()[:12],)
    else:
        expected = SCANS[scan]
    if (
        sources.get("src/control.rs") not in CONTROL
        or sources.get("src/candidate.rs") not in expected
        or sources.get("src/probe.rs") not in ("087d52db8c11", "0aaadc93a68f")
        or "edge_rows=3528 modes=2 fingerprint=eaf2f2859468ce6a" not in log
        or "verified_cases=62 rows=5316 modes=2 seed=20261227" not in log
    ):
        raise ValueError(f"unrecognized source or failed correctness check in {path}")


def capture(directory, scan):
    verify_log(directory / f"run{scan}.log", scan)
    rows, metadata, sweeps = {}, {}, {}
    with (directory / f"blocks{scan}.csv").open(newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != [
            *METADATA,
            "sweeps",
            "block",
            "order",
            "control",
            "candidate",
        ]:
            raise ValueError(f"unexpected block header for scan {scan}")
        for r in reader:
            if None in r or None in r.values():
                raise ValueError(f"incomplete block row for scan {scan}")
            key, block = (r["name"], int(r["width"])), int(r["block"])
            meta = tuple(r[k] for k in METADATA)
            count = int(r["sweeps"])
            times = [sorted(map(int, r[k].split())) for k in ("control", "candidate")]
            blocks = rows.setdefault(key, {})
            if (
                metadata.setdefault(key, meta) != meta
                or sweeps.setdefault(key, count) != count
                or count <= 0
                or not 0 <= block < BLOCKS
                or block in blocks
                or r["order"] not in ("AB", "BA")
                or any(len(v) != 41 or v[0] <= 0 for v in times)
            ):
                raise ValueError(f"invalid block {block} for scan {scan}, case {key}")
            blocks[block] = (r["order"], *times)
    encoded = json.dumps(sorted(metadata.values()), separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != INPUTS:
        raise ValueError(f"workloads or normalized outputs changed for scan {scan}")
    for (name, width), blocks in sorted(rows.items()):
        if len(blocks) != BLOCKS or any(
            blocks[i][0] == blocks[i - 1][0] for i in range(1, BLOCKS)
        ):
            raise ValueError(f"missing or unbalanced blocks for {scan} {name} {width}")
        row = [scan, name, width]
        for rank in (20, 38):
            ratios = [b[rank] / a[rank] for _, a, b in blocks.values()]
            row.extend(
                (median(ratios), sum(x < 1 for x in ratios), sum(x > 1 for x in ratios))
            )
        yield row


def report(host, scan, rows):
    # One two-sided family per capture. Ties count against both directions.
    tests, ratios = [], {}
    for _, name, width, *stats in rows:
        key = name, int(width)
        if key in ratios:
            raise ValueError(f"duplicate {scan} {key}")
        ratios[key] = []
        for i, (value, faster, slower) in enumerate((stats[:3], stats[3:])):
            ratio, wins, losses = float(value), int(faster), int(slower)
            if (
                not 0 < ratio < math.inf
                or min(wins, losses) < 0
                or wins + losses > BLOCKS
            ):
                raise ValueError(f"invalid statistics for {scan} {key}")
            ratios[key].append(ratio)
            tail = sum(
                math.comb(BLOCKS, j) for j in range(max(wins, losses), BLOCKS + 1)
            )
            tests.append((min(1, 2 * tail / 2**BLOCKS), i, wins < losses))
    if len(ratios) != 62:
        raise ValueError(f"missing cases for {scan}")

    counts = [[0, 0], [0, 0]]
    for rank, (p, metric, slower) in enumerate(sorted(tests)):
        if p * (len(tests) - rank) > 0.05:
            break
        counts[slower][metric] += 1

    cells = [host, scan]
    for group in GROUPS:
        pairs = [v for (name, _), v in ratios.items() if name in group.split()]
        cells.append("/".join(f"{median(values):.3f}" for values in zip(*pairs)))
    cells.extend(f"{a}/{b}" for a, b in counts)
    return cells


def table(host, rows, scans=SCANS):
    if len(rows) != 62 * len(scans):
        raise ValueError(f"unexpected number of rows for {host}")
    for scan in scans:
        yield report(host, scan, [r for r in rows if r[0] == scan])


def print_tables(rows):
    labels = "CPU Scan Tic-Tac-Toe Othello Dense Masked Mixed Terminal Zero Tiny Huge Faster Slower"
    for columns in ((0, 1, 2, 3, 4, 5, 11, 12), (0, 1, 6, 7, 8, 9, 10)):
        for row in (labels.split(), ["---"] * 13, *rows):
            print("| " + " | ".join(row[i] for i in columns) + " |")
        print()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--raw",
        type=Path,
        help="output directory of a timed run, including the live source if used",
    )
    cli.add_argument("--csv", type=Path, help="save the compact summary for --raw")
    args = cli.parse_args()
    tables = []
    if args.raw:
        scans = ("live",) if (args.raw / "runlive.log").exists() else SCANS
        rows = [row for scan in scans for row in capture(args.raw, scan)]
        tables.extend(table(args.raw.name, rows, scans))
        if args.csv:
            with args.csv.open("x", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(HEADER)
                writer.writerows(rows)
    else:
        if args.csv:
            cli.error("--csv requires --raw")
        paths = [HERE / f"{h.lower()}.csv" for h in HOSTS]
        if (
            hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
            != ARCHIVE
        ):
            raise ValueError("changed archive")
        for host, path in zip(HOSTS, paths, strict=True):
            with path.open(newline="") as stream:
                reader = csv.reader(stream, strict=True)
                if next(reader) != HEADER:
                    raise ValueError(f"unexpected header in {path}")
                tables.extend(table(host, list(reader)))
    print_tables(tables)


if __name__ == "__main__":
    main()
