"""Generate the seed schedule or validate both machines with the earlier decision rule."""
# usage: python3 -BS confirm.py NORTH SOUTH [X86 ARM]

import argparse
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "default/revision"))
from assess import N, read, report, require

COMMITMENTS = (
    "cd2dd7e899f91a7239b51a968ef9e3af027815f0c43538f805814c47fa28a2e8",
    "8f8316f624a3e60535dc81a45e202833bc473eb15affa317319e1ed22a95735a",
)


def schedule(keys):
    seen = set()
    for panel, digest, key in zip("ab", COMMITMENTS, keys, strict=True):
        data = key.read_bytes()
        require(
            len(data) == 32 and hashlib.sha256(data).hexdigest() == digest, "opening"
        )
        for i in range(N):
            block = hashlib.sha256(data + f"permanent/{i}".encode()).digest()
            seed = int.from_bytes(block[:8], "little")
            require(seed not in seen, "collision")
            seen.add(seed)
            yield panel, i, seed


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("keys", nargs=2, type=Path)
    cli.add_argument("files", nargs="*", type=Path)
    args = cli.parse_args()
    order = list(schedule(args.keys))
    if not args.files:
        for row in order:
            print(*row)
        sys.exit()
    require(
        len(args.files) == 2 and not args.files[0].samefile(args.files[1]), "two hosts"
    )
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "file",
            "panel",
            "case",
            "contrast",
            "median",
            "low",
            "high",
            "worst",
            "slow",
            "pairs",
            "pair_worst",
            "singles",
            "single_worst",
            "blocks",
            "dense_us",
            "auto_us",
            "dense_edges",
            "edges",
            "extra",
            "bytes",
        ]
    )
    digests = set()
    passed = True
    for path in args.files:
        digest, records = read(path, order)
        digests.add(digest)
        print(path.name, digest, file=sys.stderr)
        passed &= report(path, records, writer)
    require(len(digests) == 1, "inconsistent results")
    print("combined gate", passed, file=sys.stderr)
