# usage: python3 -BS review.py --records DIR [--summaries NEW_DIR]
"""Check the independent replay, probe selection, returns, and paired statistics."""

import argparse
import hashlib
import lzma
from pathlib import Path

from common import HERE, panels, require, sources, verify
from compare import Observation, selection, summaries
from independent import check


def lines(stream, digest):
    for data in stream:
        digest.update(data)
        yield data.decode("ascii")


def validate(records):
    sources()
    verify(
        HERE / "selection.sha256", HERE, {"source.sha256", "grid.tsv", "selection.tsv"}
    )
    runs = panels(HERE / "seeds.tsv")
    wanted = {f"{t}.tsv.xz" for t, _, _ in runs}
    require({x.name for x in records.iterdir()} == wanted, "missing or extra records")
    verify(HERE / "records.sha256", records, wanted)
    data = {}
    digests = ""
    chosen = None
    for tag, first, n in runs:
        digest = hashlib.sha256()
        with lzma.open(records / f"{tag}.tsv.xz", "rb") as file:
            checked = check(tag, first, n, lines(file, digest), chosen)
            data[tag] = [Observation(r, chosen) for r in checked]
        digests += f"{digest.hexdigest()}  {tag}.tsv\n"
        if tag == "validate":
            chosen, tables = selection(data["develop"], data["validate"])
            for name, text in tables.items():
                require((HERE / name).read_bytes() == text.encode(), f"changed {name}")
    require(
        (HERE / "streams.sha256").read_bytes() == digests.encode(), "changed streams"
    )
    return summaries(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    try:
        result = validate(args.records.resolve())
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, text in result.items():
            if args.summaries:
                (args.summaries / name).write_bytes(text.encode())
            else:
                require((HERE / name).read_bytes() == text.encode(), f"changed {name}")
    except (OSError, EOFError, lzma.LZMAError, ValueError) as error:
        raise SystemExit(f"Alias review failed. {error}") from error
    print("Checked every source fit, route assignment, payment, and paired comparison")


if __name__ == "__main__":
    main()
