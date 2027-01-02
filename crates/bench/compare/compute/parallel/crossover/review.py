"""Verify the complete process schedule and recompute all comparisons offline."""

import argparse
import gzip
import sys
import zlib
from itertools import product
from pathlib import Path

import capture
import panels as p


def validate(runtime, frozen, keys, registered):
    p.require(
        runtime["source"] == p.sha(frozen)
        and runtime["commitment"] == p.commitment(keys),
        "source or panel identity",
    )
    capture.check_build(runtime["build"])
    if registered:
        p.require(
            runtime["build"] == p.load(p.HERE / "binaries.json"),
            "registered builds changed",
        )
    board = runtime["board"]
    p.require(
        set(board) == {"name", "driver_version", "memory.total"}
        and all(isinstance(x, str) and x.strip() for x in board.values())
        and int(board["memory.total"]) > 0
        and all(
            isinstance(runtime[k], str) and runtime[k]
            for k in ("python", "machine", "system")
        ),
        "hardware or environment",
    )
    p.require(
        all(type(runtime[k]) is int for k in ("started", "finished", "elapsed_ns"))
        and 0 < runtime["started"] < runtime["finished"]
        and runtime["elapsed_ns"] > 0,
        "session time",
    )


def measured(raw):
    # All timed calls are sequential, including warm groups and the first labels.
    total = 0
    for line in raw.splitlines():
        fields = line.split()
        if fields and fields[0] == b"cell":
            total += sum(map(int, fields[-9:-3]))
        elif fields and fields[0] == b"clock":
            total += int(fields[-1])
        else:
            raise ValueError("unknown worker output")
    return total


def unpack(folder, groups, runtime):
    payload = {}
    last = 0
    for (key, cells), row in zip(groups.items(), runtime["runs"], strict=True):
        name = "-".join(key)
        p.require(
            row["name"] == name and row["request"] == p.sha(p.requests(cells)),
            "process order or request",
        )
        start, end, elapsed = row["start_ns"], row["end_ns"], row["worker_ns"]
        p.require(
            all(type(x) is int for x in (start, end, elapsed))
            and last <= start < end <= runtime["elapsed_ns"]
            and 0 < elapsed <= end - start,
            "overlap or process duration",
        )
        raw = gzip.decompress((folder / f"{name}.txt.gz").read_bytes())
        p.require(
            p.sha(raw) == row["output"] and 0 < measured(raw) <= elapsed,
            "worker output or time exceeds process",
        )
        payload[key] = raw
        last = end
    return payload


def verify(folder, fresh=False):
    files = {"-".join(job) + ".txt.gz" for job in product(p.FAMILIES, p.PANELS, p.ARMS)}
    files.add("runtime.json")
    p.require(
        folder.is_dir()
        and {v.name for v in folder.iterdir()} == files
        and all((folder / name).is_file() for name in files),
        "missing or unexpected records",
    )
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    keys = p.load(p.HERE / "reveals.json")
    groups = capture.schedule(keys)
    if not fresh:
        p.checked(p.HERE / "records.sha256", p.listing(folder, folder.iterdir()))
    runtime = p.load(folder / "runtime.json")
    validate(runtime, frozen, keys, not fresh)
    payload = unpack(folder, groups, runtime)
    import results

    return results.analyze(keys, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fresh and (not args.out or args.out.resolve() == p.HERE):
        parser.error("choose a separate output directory for a new run")
    tables = verify(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in tables.items():
            with (args.out / name).open("xb") as stream:
                stream.write(data)
    else:
        for name, data in tables.items():
            p.checked(p.HERE / name, data)
    print("Verified 32 serial processes and recomputed the crossover tables.")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        EOFError,
        zlib.error,
    ) as error:
        sys.exit(f"Crossover review failed: {error}")
