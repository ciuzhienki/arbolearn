"""Compare measured device-host decisions to the separate generic model worker."""

import argparse
import gzip
import subprocess
from collections import Counter
from pathlib import Path

from records import decode, ints
from workload import HERE, PANELS, WIDTHS, load, require, workloads


def verify(worker, raw):
    runs = decode(gzip.decompress(raw.read()), workloads(load(HERE / "reveals.json")))
    cases = []
    for panel in PANELS:
        for w in WIDTHS:
            first = runs[f"{panel}-{w}-32-1024"]
            second = runs[f"{panel}-{w}-128-1024"]
            for begin in range(0, 1024, 32):
                roots = first.roots[begin : begin + 32]
                ids = [key for r in roots for key in r[:2]]
                cases.append((w, [w, first.params[3], *ids], first, second, begin))
    requests = "".join(" ".join(map(str, keys)) + "\n" for _, keys, *_ in cases)
    result = subprocess.run(
        [worker], input=requests, text=True, capture_output=True, check=True
    )
    lines = iter(result.stdout.splitlines())
    differences = Counter()
    counts = Counter()
    for w, keys, first, second, begin in cases:
        require(
            list(map(int, next(lines).split())) == [*keys, *first.model[5:7]],
            "worker request",
        )
        for root in first.roots[begin : begin + 32]:
            require(ints(next(lines).split()[0]) == root[2], "different exact values")
        for run in (first, second):
            roots = run.roots[begin : begin + 32]
            while True:
                line = next(lines).split()
                if line[0] == "F4":
                    break
                method = line[0]
                for j, r in enumerate(roots):
                    label, b, s, k, a, *rest = line if j == 0 else next(lines).split()
                    require(
                        label == method
                        and (int(b), int(s), int(k)) == (run.params[1], *r[:2]),
                        "worker labels",
                    )
                    if method == "K0.25":
                        require(
                            ints(rest[3]) == r[4] and int(rest[0]) == r[6],
                            "credit shape",
                        )
                    for ref, index in (("T16", 2), (run.fixed, 6), ("K0.25", 3)):
                        if method == ref:
                            counts[index] += 1
                            differences[index] += int(a) != r[3][index]
            for index in (4, 5):
                tag, decisions = line if index == 4 else next(lines).split()
                require(tag == ("F4" if index == 4 else "F8"), "flat label")
                differences[index] += sum(
                    a != r[3][index]
                    for a, r in zip(ints(decisions), roots, strict=True)
                )
                counts[index] += 32
    require(
        next(lines, None) is None
        and len(counts) == 5
        and set(counts.values()) == {8192},
        "comparison count",
    )
    for index, label in enumerate(("T16", "K", "F4", "F8", "C"), start=2):
        print(
            label,
            differences[index],
            "changes across",
            counts[index],
            "root-budget pairs",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker")
    cli.add_argument("observations", type=Path)
    args = cli.parse_args()
    with args.observations.open("rb") as f:
        verify(args.worker, f)
