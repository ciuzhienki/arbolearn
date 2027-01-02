"""Check the retained host builds after replaying the archived device logs."""

import argparse
import json
from pathlib import Path

BUILDS = {
    "prepare": "2210c473fa0fc6248202c2de88295f7c33089a591abf74c74fcc328fb41615e0",
    "host": "595af01fdca5d284f1b5830065f20434b7b05b658fdc65b920936efdf63f53f1",
}


def verify(records, study):
    """Check archive metadata and count approximate mismatches after collection."""
    first = next(records)
    if first["kind"] != "start" or first["binaries"] != BUILDS:
        raise ValueError("unexpected archived executable fingerprints")
    if study == "blocks":
        return
    seen = set()
    for row in records:
        if row["kind"] != "done":
            continue
        case = row["cohort"], row["page"], row["b"]
        data = row["digests"]
        if case in seen or data["full"] == data["newton"]:
            raise ValueError("prediction mismatch count changed")
        seen.add(case)
    expected = {("stress", 1), ("new", 1), ("new", 32)}
    if seen != {(label, p, size) for label, size in expected for p in range(6)}:
        raise ValueError("incomplete request set")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("blocks", "bitwise"))
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    with (args.records / "timing.jsonl").open() as stream:
        verify(map(json.loads, stream), args.study)
