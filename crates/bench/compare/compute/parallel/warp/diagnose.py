"""Post hoc paired checks on budget changes, prediction changes, and slow calls."""

import argparse
import gzip
import sys
from pathlib import Path

import panels as p
import results


def quality(before, after):
    gains = []
    options = []
    changed = same_tree = 0
    for a, b in zip(before, after, strict=True):
        p.require((a.q, a.state, a.key) == (b.q, b.state, b.key), "unpaired root")
        changed += a.action != b.action
        same_tree += a.visits == b.visits
        gains.append(a.q[b.action] - a.q[a.action])
        best = [
            max(q for q, count in zip(r.q, r.visits, strict=True) if count)
            for r in (a, b)
        ]
        options.append(best[1] - best[0])
    return (
        len(gains),
        same_tree,
        changed,
        sum(x > 0 for x in gains),
        sum(x < 0 for x in gains),
        sum(x >= 4 for x in gains),
        sum(x <= -4 for x in gains),
        min(gains),
        max(gains),
        sum(gains),
        sum(options),
        sum(gains) - sum(options),
    )


def clocks(run, method):
    a, g = (run.pairs["full", m] for m in (method, "g"))
    p.require(len(a) == len(g) == 16, "unmatched times")
    ratios = [x / y for x, y in zip(a, g, strict=True)]
    return (
        sum(a),
        sum(g),
        sum(x > 1 for x in ratios),
        ratios.index(max(ratios)) + 1,
        f"{max(ratios):.10g}",
    )


def encode(header, rows):
    lines = ["\t".join(header.split())]
    for row in rows:
        p.require(len(row) == len(header.split()), "column count")
        lines.append("\t".join(map(str, row)))
    return ("\n".join(lines) + "\n").encode()


def describe(runs):
    clock_rows, changes = [], []
    for panel in p.PANELS:
        for w, mode in p.TASKS:
            small, big = [runs[p.name(panel, w, b, 1024, mode)] for b in p.BUDGETS]
            changes.append((panel, w, mode, "budget", *quality(small.roots, big.roots)))
            for b in p.BUDGETS:
                if mode == "net":
                    a, z = [
                        runs[p.name(panel, w, b, 1024, m)] for m in ("local", "net")
                    ]
                    diff = quality(a.roots, z.roots)
                    p.require(diff[1] == diff[0], "different root allocations")
                    changes.append((panel, w, mode, f"value{b}", *diff))
                for n in p.SIZES:
                    key = p.name(panel, w, b, n, mode)
                    for method in p.methods(w)[1:]:
                        clock_rows.append((key, method, *clocks(runs[key], method)))
    return {
        "change.tsv": encode(
            "panel width model factor roots same_counts changed gains losses large_gains large_losses minimum maximum net coverage selection",
            changes,
        ),
        "tails.tsv": encode(
            "key method sum_ns global_ns slower worst_pair worst_ratio",
            clock_rows,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = args.records / "paired.txt.gz"
    raw = source.read_bytes()
    expected = (p.HERE / "records.sha256").read_text().splitlines()
    p.require(f"{p.sha(raw)}  {source.name}" in expected, "changed clocks")
    cases = p.cells(p.load(p.HERE / "reveals.json"))
    for name, data in describe(results.decode(gzip.decompress(raw), cases)).items():
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / name).open("xb") as stream:
                stream.write(data)
        else:
            p.checked(p.HERE / name, data)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, EOFError) as exc:
        sys.exit(f"Secondary check failed: {exc}")
