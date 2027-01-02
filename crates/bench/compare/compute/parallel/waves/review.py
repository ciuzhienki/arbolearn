"""Validate observations and reproduce tables. This reader has no device dependency."""

import argparse
import gzip
import json
import sys
from pathlib import Path

from analysis import analyze
from workload import (
    HERE,
    checked,
    commitment,
    listing,
    load,
    require,
    sha,
    sources,
    workloads,
)


def verify(folder, fresh=False):
    frozen = sources()
    checked(HERE / "source.sha256", frozen)
    reveals = load(HERE / "reveals.json")
    cells = workloads(reveals)
    files = {p.name for p in folder.iterdir()}
    require(
        files == {"paired.txt.gz", "runtime.json", "sensors.json.gz"},
        "unexpected or missing records",
    )
    if not fresh:
        checked(HERE / "records.sha256", listing(folder, folder.iterdir()))
    runtime = load(folder / "runtime.json")
    require(
        runtime["keys"] == commitment(reveals) and runtime["source"] == sha(frozen),
        "changed workload",
    )
    require(len(bytes.fromhex(runtime["binary"])) == 32, "binary digest")
    require(
        runtime["board"]["name"] and int(runtime["board"]["memory.total"]) > 0,
        "board identity",
    )
    elapsed = runtime["finished"] - runtime["started"]
    require(0 < runtime["elapsed"] < elapsed, "session duration")
    sensors = json.loads(gzip.decompress((folder / "sensors.json.gz").read_bytes()))
    require(
        sum(j["wall_ns"] for j in sensors) + runtime["elapsed"] <= elapsed,
        "overlapping measurements",
    )
    end = runtime["started"]
    for j in sensors:
        start = j["samples"][0][0]
        require(end <= start < runtime["finished"], "monitor order")
        end = j["samples"][-1][0]
    payload = gzip.decompress((folder / "paired.txt.gz").read_bytes())
    return analyze(cells, payload, sensors, reveals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="validate a new capture without comparing clocks",
    )
    parser.add_argument(
        "--out", type=Path, help="write tables without overwriting any existing file"
    )
    args = parser.parse_args()
    if args.fresh and (args.out is None or args.out.resolve() == HERE):
        parser.error("a fresh run requires a separate output directory")
    tables = verify(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in tables.items():
            with (args.out / name).open("xb") as f:
                f.write(data)
    else:
        for name, data in tables.items():
            checked(HERE / name, data)
    print("Verified 24 cells, 14 isolated loads and", len(tables), "summary tables.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, EOFError) as e:
        sys.exit(f"Wave review failed: {e}")
