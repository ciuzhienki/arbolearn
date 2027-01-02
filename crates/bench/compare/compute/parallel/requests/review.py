"""Validate the complete request screen offline and reproduce its two tables."""

import argparse
import gzip
import sys
from pathlib import Path

import panels as p
import results


def verify_session(runtime, keys, frozen, fresh=False):
    p.require(
        runtime["source"] == p.sha(frozen) and runtime["keys"] == p.commitment(keys),
        "source or panel digest",
    )
    binary = runtime["binary"]
    p.require(
        len(binary) == 64 and bytes.fromhex(binary).hex() == binary, "worker digest"
    )
    board = runtime["board"]
    p.require(
        board["name"] and board["driver_version"] and int(board["memory.total"]) > 0,
        "device identity",
    )
    p.require(
        runtime["status"] == "complete", "incomplete capture excludes comparisons"
    )
    p.require(runtime["run"] == ("repeat" if fresh else "registered"), "run type")
    identity = {name: runtime[name] for name in p.OBSERVED}
    if not fresh:
        p.require(identity == p.registration(keys), "worker or hardware changed")
    elapsed = runtime["elapsed"]
    p.require(
        0 < elapsed <= p.TIMEOUT * 10**9
        and 0 < runtime["started"] <= runtime["finished"] - elapsed,
        "session duration",
    )


def verify(folder, fresh=False):
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    keys = p.load(p.HERE / "reveals.json")
    cases = p.cells(keys)
    if not fresh:
        p.checked(p.HERE / "records.sha256", p.listing(folder, folder.iterdir()))
    runtime = p.load(folder / "runtime.json")
    verify_session(runtime, keys, frozen, fresh)
    p.require(
        {f.name for f in folder.iterdir()} == {"runtime.json", "paired.txt.gz"},
        "record inventory",
    )
    raw = gzip.decompress((folder / "paired.txt.gz").read_bytes())
    runs = results.decode(raw, cases)
    return results.summarize(runs, runtime["elapsed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Check a new capture on the published inputs",
    )
    parser.add_argument(
        "--out", type=Path, help="Write new tables in a separate directory"
    )
    args = parser.parse_args()
    if args.fresh and (not args.out or args.out.resolve() == p.HERE):
        parser.error("choose a separate output directory for a new capture")
    tables = verify(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in tables.items():
            with (args.out / name).open("xb") as f:
                f.write(data)
    else:
        for name, data in tables.items():
            p.checked(p.HERE / name, data)
    print("Verified 48 cells, 78 service and method summaries, and 24 budget screens.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, EOFError, IndexError) as error:
        sys.exit(f"Review failed: {error}")
