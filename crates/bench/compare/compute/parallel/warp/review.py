"""Recompute the registered tables offline from the three record files."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import panels as p
import results


def verify_session(runtime, profiles, keys, frozen):
    p.require(
        runtime["source"] == p.sha(frozen)
        and runtime["keys"] == p.commitment(keys)
        and runtime["weights"] == p.weights(),
        "source, panel or weight digest",
    )
    binary = runtime["binary"]
    p.require(
        len(binary) == 64 and bytes.fromhex(binary).hex() == binary, "worker digest"
    )
    p.require(
        runtime["board"]["name"] and int(runtime["board"]["memory.total"]) > 0,
        "device identity",
    )
    started, finished, elapsed = (
        runtime["started"],
        runtime["finished"],
        runtime["elapsed"],
    )
    p.require(
        0 < elapsed < finished - started
        and elapsed + sum(record["wall_ns"] for record in profiles)
        <= finished - started,
        "session time",
    )
    last = started + elapsed
    for record in profiles:
        samples = record["samples"]
        p.require(
            samples and last <= samples[0][0] <= samples[-1][0] <= finished,
            "overlapping profiles",
        )
        last = samples[-1][0]


def verify(folder, fresh=False):
    p.require(
        {f.name for f in folder.iterdir()}
        == {"runtime.json", "paired.txt.gz", "sensors.json.gz"},
        "record inventory",
    )
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    keys = p.load(p.HERE / "reveals.json")
    cases = p.cells(keys)
    if not fresh:
        p.checked(p.HERE / "records.sha256", p.listing(folder, folder.iterdir()))
    profiles = json.loads(gzip.decompress((folder / "sensors.json.gz").read_bytes()))
    verify_session(p.load(folder / "runtime.json"), profiles, keys, frozen)
    data = gzip.decompress((folder / "paired.txt.gz").read_bytes())
    runs = results.decode(data, cases)
    tables = results.summarize(runs, profiles, keys)
    results.replay(runs)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Verify a new capture on the published inputs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Write tables to new files instead of comparing the checked-in summaries",
    )
    args = parser.parse_args()
    if args.fresh and (not args.out or args.out.resolve() == p.HERE):
        parser.error("choose a separate output directory for a fresh capture")
    tables = verify(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in tables.items():
            with (args.out / name).open("xb") as f:
                f.write(data)
    else:
        for name, data in tables.items():
            p.checked(p.HERE / name, data)
    print("Verified 36 cells, 78 full contrasts, 78 finish contrasts, and 22 profiles.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, EOFError, IndexError) as error:
        sys.exit(f"Review failed: {error}")
