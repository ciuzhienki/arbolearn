"""Verify both probes and the complete serial schedule before rebuilding the summaries."""

import argparse
import gzip
import sys
import zlib
from pathlib import Path

import capture
import panels as p
import results
from crossover import review as prior


def probes(folder, runtime):
    transcript = None
    last = 0
    for arm, row in zip(results.PROBES, runtime["probes"], strict=True):
        name = f"probe-{arm}"
        start, end, elapsed = row["start_ns"], row["end_ns"], row["worker_ns"]
        p.require(
            row["name"] == name
            and row["request"] == p.sha(b"")
            and all(type(t) is int for t in (start, end, elapsed))
            and last <= start < end <= runtime["elapsed_ns"]
            and 0 < elapsed <= end - start,
            "probe order or duration",
        )
        raw = gzip.decompress((folder / f"{name}.txt.gz").read_bytes())
        p.require(row["output"] == p.sha(raw), "probe digest")
        p.require(transcript is None or raw == transcript, "probe order dependence")
        transcript = raw
        last = end
    p.require(last <= runtime["runs"][0]["start_ns"], "probe overlaps timing")
    return transcript


def session(folder, groups, runtime, frozen, keys, fresh, pending=False):
    files = {"-".join(job) + ".txt.gz" for job in groups}
    files.update(f"probe-{arm}.txt.gz" for arm in results.PROBES)
    if not pending:
        files.add("runtime.json")
    p.require(
        folder.is_dir()
        and {path.name for path in folder.iterdir()} == files
        and all((folder / name).is_file() for name in files),
        "missing or unexpected records",
    )
    p.require(runtime["mode"] == ("replay" if fresh else "registered"), "capture mode")
    prior.validate(runtime, frozen, keys, not fresh)
    matches = runtime["build"] == p.load(p.HERE / "binaries.json")
    p.require(runtime["matches_registration"] is matches, "build match flag")
    if not fresh:
        p.require(
            p.load(p.HERE / "attempt.json") == capture.attempt(runtime),
            "attempt mismatch",
        )
        if not pending:
            p.checked(p.HERE / "records.sha256", p.listing(folder, folder.iterdir()))
    transcript = probes(folder, runtime)
    payload = prior.unpack(folder, groups, runtime)
    return payload, transcript


def verify(folder, fresh=False):
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    keys = p.load(p.HERE / "reveals.json")
    groups = capture.schedule(keys)
    payload, transcript = session(
        folder, groups, p.load(folder / "runtime.json"), frozen, keys, fresh
    )
    return results.analyze(keys, payload, transcript)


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
    print("Verified both probes and 16 serial processes.")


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
        sys.exit(f"Prefix review failed: {error}")
