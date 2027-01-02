"""Hash compact CPU records without parsing or reformatting the float arrays."""

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

TIMES = {b"ms", b"preparation_ms"}
OUTPUTS = {b"first", b"final", b"losses", b"repeat_weights_max_spread"}
# These six fields of the compact export are numbers or flat numeric arrays.
FIELD = re.compile(
    rb',"(ms|preparation_ms|first|final|losses|repeat_weights_max_spread)":'
    rb'(?:\[[0-9eE.,+-]+\]|[0-9eE.+-]+)(?=,")'
)


def hashes(data):
    matches = list(FIELD.finditer(data))
    if {m[1] for m in matches} != TIMES | OUTPUTS or len(matches) != 6:
        raise ValueError("expected a compact --benchmark-packed record")

    def omit(fields):
        view = memoryview(data)
        digest = hashlib.sha256()
        pos = 0
        for match in matches:
            if match[1] in fields:
                digest.update(view[pos : match.start()])
                pos = match.end()
        digest.update(view[pos:])
        return digest.hexdigest()

    return hashlib.sha256(data).hexdigest(), omit(TIMES), omit(TIMES | OUTPUTS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("steps", "record_sha256", "untimed_sha256", "replay_sha256"))
    for steps in (2, 12, 18, 32):
        writer.writerow(
            (steps, *hashes((args.directory / f"stu{steps}.json").read_bytes()))
        )
