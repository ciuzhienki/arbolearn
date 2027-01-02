"""Recompute the game oracle, check each search, and rebuild the summary."""

import argparse
import gzip
import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

from cases import oracle, panel
from collect import HERE, checked, manifest

HEADER = "case key budget strict declared stop action visits mask rows nodes bounds"
METRICS = [
    "runs",
    "solved",
    "false_proof",
    "unconfirmed_proof",
    "unsupported",
    "ambiguous",
    "missed",
    "all_out",
    "real_miss",
    "visited",
    "covered",
    "visits",
    "calls",
    "nodes",
]
VERSIONS = ("before", "after")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(row, index, info, case):
    case_id, key, budget, strict, declared = map(int, row[:5])
    stamp = (case_id, strict, budget, declared)
    require(index == stamp and key == info[0], f"case or position mismatch {stamp}")
    legal, real, machine = info[1:]
    values, possible, certain = real if strict else machine
    action, visits, mask, calls, nodes = map(int, row[6:11])
    require(legal & (1 << action) and not mask & ~legal, f"illegal action {stamp}")
    require(
        0 < calls <= nodes and 0 < mask.bit_count() <= visits <= budget, f"work {stamp}"
    )
    require(row[5] in {"Solved", "Budget", "Stuck"}, f"unexpected stop {stamp}")
    require(row[5] != "Budget" or visits == budget, f"budget {stamp}")
    solved = row[5] == "Solved"
    bounds = [tuple(map(float, pair.split(","))) for pair in row[11].split()]
    require(
        len(bounds) == case.n
        and all(len(pair) == 2 and all(map(math.isfinite, pair)) for pair in bounds),
        f"bounds {stamp}",
    )

    def inside(v):
        return all(l <= x <= h for (l, h), x in zip(bounds, v, strict=True))

    bad = action not in possible
    ambiguous = not bad and action not in certain
    return dict(
        zip(
            METRICS,
            (
                1,
                solved,
                solved and bad,
                solved and ambiguous,
                bad,
                ambiguous,
                not all(map(inside, values)),
                not any(map(inside, values)),
                not all(map(inside, real[0])),
                mask.bit_count(),
                any(mask & (1 << a) for a in possible),
                visits,
                calls,
                nodes,
            ),
            strict=True,
        )
    )


def records(folder, version):
    raw = gzip.decompress((folder / f"{version}.tsv.gz").read_bytes())
    header, *rows = raw.decode("ascii").splitlines()
    require(header.split("\t") == HEADER.split(), "bad header")
    require(len(rows) == 7104, f"incomplete records in {version}")
    return sha256(raw).hexdigest(), rows


def summarize(folder):
    streams = [records(folder, v) for v in VERSIONS]
    witnesses = "".join(
        f"{s[0]}  {name}.tsv\n" for name, s in zip(VERSIONS, streams, strict=True)
    )
    groups = defaultdict(Counter)
    cases = list(panel())
    require(len(cases) == len({c.line() for c in cases}) == 888, "design mismatch")
    labels = list(map(oracle, cases))
    grid = product(range(len(cases)), (0, 1), (32, 128), (0, 1))
    for index, old, new in zip(grid, streams[0][1], streams[1][1], strict=True):
        i, strict, budget, declared = index
        case = cases[i]
        require(declared or old == new, f"control changed {index}")
        for variant, line in zip(VERSIONS, (old, new), strict=True):
            row = line.split("\t")
            require(len(row) == 12, f"field count {index}")
            metrics = decode(row, index, labels[i], case)
            if variant == "after":
                require(
                    not metrics["false_proof"] and not metrics["missed"],
                    f"repair failed {index}",
                )
            groups[case.family, case.n, budget, strict, declared, variant].update(
                metrics
            )
    names = ["family", "players", "budget", "strict", "declared", "build"] + METRICS
    rows = ["\t".join(names)]
    for key, counts in sorted(groups.items()):
        rows.append("\t".join(map(str, (*key, *(counts[m] for m in METRICS)))))
    return {"results.tsv": "\n".join(rows) + "\n", "rows.sha256": witnesses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    list(checked(HERE, manifest("source.sha256")))
    if args.source:
        list(checked(args.source, manifest("inputs.sha256")))
    for name, text in summarize(args.records).items():
        if args.write:
            with (args.write / name).open("x", encoding="ascii", newline="") as target:
                target.write(text)
        else:
            require(
                (HERE / name).read_bytes() == text.encode("ascii"),
                f"mismatch in {name}",
            )
    print("Checked both builds, 888 cases and 14,208 searches.")


if __name__ == "__main__":
    main()
