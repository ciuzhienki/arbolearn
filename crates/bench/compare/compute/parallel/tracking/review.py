"""Verify both process records and recompute all paired comparisons offline."""

import argparse
import gzip
import sys
from pathlib import Path

from panels import ARMS, HERE, checked, commitment, listing, load, require, sha, sources
from results import analyze


def verify(folder, fresh=False):
    expected = {"runtime.json", "ab.txt.gz", "aa.txt.gz"}
    require(
        {p.name for p in folder.iterdir()} == expected, "missing or unexpected records"
    )
    data = sources()
    checked(HERE / "source.sha256", data)
    reveals = load(HERE / "reveals.json")
    if not fresh:
        checked(HERE / "records.sha256", listing(folder, folder.iterdir()))
    runtime = load(folder / "runtime.json")
    require(
        runtime["source"] == sha(data) and runtime["commitment"] == commitment(reveals),
        "input identity",
    )
    require(
        runtime["board"]["name"] and int(runtime["board"]["memory.total"]) > 0,
        "device identity",
    )
    workers = runtime["binaries"]
    require(
        set(workers) == set(ARMS)
        and len(set(workers.values())) == 2
        and all(len(bytes.fromhex(v)) == 32 for v in workers.values()),
        "worker hashes",
    )
    require(
        min(runtime[k] for k in ARMS) > 0
        and sum(runtime[k] for k in ARMS) <= runtime["finished"] - runtime["started"],
        "overlap",
    )
    return analyze(
        reveals,
        {k: gzip.decompress((folder / (k + ".txt.gz")).read_bytes()) for k in ARMS},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fresh and (args.out is None or args.out.resolve() == HERE):
        parser.error("a new run needs a separate output directory")
    tables = verify(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True)
        for name, data in tables.items():
            with (args.out / name).open("xb") as f:
                f.write(data)
    else:
        for name, data in tables.items():
            checked(HERE / name, data)
    print("Verified 60 test cells and 36 control cells.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, EOFError) as error:
        sys.exit(f"Tracking review failed: {error}")
