"""Cross-check action signatures and summarize equal-rank lookup costs."""
# usage: python3 -BS lookup.py X86 ARM

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

CASES = {
    "short": 32,
    "menu": 256,
    "large": 4096,
    "buffer": 65536,
    "peak": 4096,
    "wide": 255,
    "sparse": 4096,
    "long": 4096,
    "prefix": 4096,
}
METHODS = ("prior", "array", "narrow", "flat", "bands")
K = 16384


def read(path):
    signatures = {}
    rows = {}
    for line in path.read_text().splitlines():
        case, seed, digest, method, *items = line.split()
        values = list(map(int, items))
        key = (case, int(seed))
        if signatures.setdefault(key, int(digest)) != int(digest):
            raise ValueError("signature mismatch")
        if (key, method) in rows or len(values) != 8 or min(values) <= 0:
            raise ValueError(line)
        rows[key, method] = values
    expected = {
        ((c, s), arm)
        for c in CASES
        for s in range(41, 49)
        for arm in METHODS
        if arm != "narrow" or c not in {"long", "prefix", "wide"}
    }
    if set(rows) != expected:
        raise ValueError(sorted(set(rows) ^ expected))
    return signatures, rows


def report(paths):
    reference = None
    for name, path in zip(("x86", "arm"), paths, strict=True):
        signatures, rows = read(path)
        if reference is not None and reference != signatures:
            raise ValueError("changed draws")
        reference = signatures
        by_case = defaultdict(list)
        for ((case, _), arm), (storage, first, setup, cold, *runs) in rows.items():
            hot = median(runs)
            by_case[case, arm].append(
                [storage, first, setup, cold / K, hot / K, (setup + hot) / K]
            )
        print(
            name,
            len(rows),
            "case, method, bytes, cold and repeated setup ns, first and warm lookup ns, with setup",
        )
        for c in CASES:
            for arm in METHODS:
                group = by_case.get((c, arm))
                if group:
                    print(
                        c,
                        arm,
                        *[round(median(xs), 3) for xs in zip(*group, strict=True)],
                    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=2)
    report(cli.parse_args().paths)
