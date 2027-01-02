"""Validate observations and reproduce tables. This reader has no device dependency."""

import argparse
import csv
import gzip
import json
import math
import struct
import sys
from pathlib import Path

from formatting import analyze
from inputs import (
    HERE,
    cells,
    checked,
    commitment,
    listing,
    load,
    require,
    sha,
    sources,
)


def training(folder, runtime):
    weights = (folder / "stations.f32").read_bytes()
    fixed = load(HERE / "commitments.json")["weights"]
    require(
        sha(weights) == runtime["weights"] == fixed and len(weights) == 50180,
        "missing or changed model",
    )
    require(
        all(math.isfinite(v) for (v,) in struct.iter_unpack("<f", weights)),
        "nonfinite network",
    )
    rows = list(
        csv.reader((folder / "training.tsv").read_text().splitlines(), delimiter="\t")
    )
    require(rows[0] == ["stage", "rows", "edges", "updates", "mse", "ns"], "training header")
    expected = [
        ("maps", 128, 0, 0),
        ("labels", 1048576, 33554432, 0),
        ("features", 65536, 2097152, 0),
        ("setup", 0, 0, 0),
        ("immediate", 65536, 0, 0),
        ("initial", 65536, 0, 0),
        *((f"epoch{i + 1}", 65536, 0, 512) for i in range(8)),
        ("final", 65536, 0, 0),
        ("save", 0, 0, 0),
        ("total", 65536, 35651584, 4096),
    ]
    for (stage, n, edges, updates, mse, ns), exp in zip(
        rows[1:], expected, strict=True
    ):
        require(
            (stage, int(n), int(edges), int(updates)) == exp and int(ns) > 0,
            "training accounting",
        )
        if stage in ("immediate", "initial", "final") or stage.startswith("epoch"):
            require(math.isfinite(float(mse)) and float(mse) >= 0, "training loss")
        else:
            require(mse == "-", "unexpected loss")
    require(sum(int(r[-1]) for r in rows[1:-1]) <= int(rows[-1][-1]), "training total")


def verify(folder, fresh=False):
    files = {p.name for p in folder.iterdir()}
    require(
        files
        == {
            "paired.txt.gz",
            "runtime.json",
            "sensors.json.gz",
            "stations.f32",
            "training.tsv",
        },
        "unexpected or missing records",
    )
    frozen = sources()
    checked(HERE / "source.sha256", frozen)
    reveals = load(HERE / "reveals.json")
    cases = cells(reveals)
    if not fresh:
        checked(HERE / "records.sha256", listing(folder, folder.iterdir()))
    runtime = load(folder / "runtime.json")
    training(folder, runtime)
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
    end = runtime["started"] + runtime["elapsed"]
    for j in sensors:
        start = j["samples"][0][0]
        require(end <= start < runtime["finished"], "monitor order")
        end = j["samples"][-1][0]
    require(end <= runtime["finished"], "sensor overrun")
    payload = gzip.decompress((folder / "paired.txt.gz").read_bytes())
    return analyze(cases, payload, sensors, reveals)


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
    print(
        "Verified training records, 12 cells, 20 isolated loads and",
        len(tables),
        "summary tables.",
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, EOFError, IndexError) as e:
        sys.exit(f"Neural review failed: {e}")
