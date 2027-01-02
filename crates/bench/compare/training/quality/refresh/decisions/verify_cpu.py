"""Reproduce a prefix on a second CPU and compare every decompressed byte."""

import argparse
import hashlib
import lzma
from pathlib import Path

from review import HERE, seeds


def compare(reference, check, count):
    digest = hashlib.sha256()
    with lzma.open(reference) as expected, lzma.open(check) as actual:
        for i in range(count * 6):
            data = actual.readline()
            if not data or data != expected.readline():
                raise ValueError(f"{check.name} differs at case {i + 1}")
            digest.update(data)
        if actual.read(1):
            raise ValueError("extra case")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    for panel, (_, _, total) in seeds():
        if not 1 <= args.count <= total:
            parser.error("count outside panel")
        name = f"{panel}.jsonl.xz"
        print(
            panel, args.count, compare(HERE / name, args.directory / name, args.count)
        )


if __name__ == "__main__":
    main()
