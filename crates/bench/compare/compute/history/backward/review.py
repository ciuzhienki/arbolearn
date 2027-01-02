"""Verify the saved records, check every fit, and rebuild the compact tables."""

import argparse
import gzip
import json
from pathlib import Path

from audit import inspect, select
from report import summaries
from run import FLAGS, LIB
from world import HERE, METHODS, PHASES, require, seeds, sha, signed, sources, text


def inventory(folder):
    expected = {"selected.tsv", "environment.json"}
    for name in PHASES:
        expected.update({name + ".input", name + ".bin.gz"})
    paths = list(folder.iterdir())
    require({p.name for p in paths} == expected, "missing or extra record")
    require(all(p.is_file() and not p.is_symlink() for p in paths), "record type")
    return signed(expected, folder)


def verify(folder, retrained=False, export=None):
    manifest = inventory(folder)
    if not retrained and export is None:
        require(manifest == (HERE / "records.sha256").read_text(), "archive digest")
    info = json.loads((folder / "environment.json").read_text())
    require(
        info["source"] == sources() and info["threads"] == 1 and info["nice"] >= 15,
        "source or process metadata",
    )
    require(info["flags"] == [*FLAGS, *LIB, "-Cstrip=symbols (worker)"], "build flags")
    require(
        all(
            info[key]
            for key in ("arch", "cpu", "kernel", "python", "rustc", "worker", "sync")
        ),
        "missing environment",
    )
    fixed = (folder / "selected.tsv").read_bytes()
    require(sha(fixed) == info["selected"], "selected digest")
    require(set(info["phases"]) == set(PHASES), "unknown phase")
    results = {}
    payload = [("phase", "sha256")]
    clocks = [info["total_ns"]]
    for name, seed in seeds().items():
        samples = (folder / (name + ".input")).read_bytes()
        output = gzip.decompress((folder / (name + ".bin.gz")).read_bytes())
        groups, digest, error = inspect(name, seed, samples, output)
        entry = info["phases"][name]
        require(
            digest == entry["payload"] and 0 <= entry["max_error"] < 2e-11,
            "phase mismatch",
        )
        require(abs(error - entry["max_error"]) < 1e-13, "numerical check")
        require(
            len(groups) == (3 if name == "screen" else 1) * 4 * len(METHODS),
            "incomplete phase",
        )
        payload.append((name, digest))
        if name == "develop":
            require(select(groups).encode() == fixed, "control selection")
        clocks.extend(
            entry[key + "_ns"] for key in ("input", "worker", "packing", "audit")
        )
        results.update(groups)
    require(
        all(
            len(t) == 3 and t[0] > 0 and all(isinstance(k, int) and k >= 0 for k in t)
            for t in clocks
        ),
        "process clocks",
    )
    require(sum(v[0] for v in clocks[1:]) <= clocks[0][0], "stage duration")
    tables = summaries(results)
    tables["records.sha256"] = manifest
    tables["payload.tsv"] = text(payload)
    for name, body in tables.items():
        if export is not None:
            (export / name).write_text(body)
        elif not retrained or name not in {"records.sha256", "costs.tsv"}:
            require((HERE / name).read_text() == body, name)
        elif name == "costs.tsv":
            require(
                [r.split("\t")[:-3] for r in (HERE / name).read_text().splitlines()]
                == [r.split("\t")[:-3] for r in body.splitlines()],
                "deterministic costs",
            )
    print("Verified all evidence and fitted decisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    verify(args.records, args.retrained)


if __name__ == "__main__":
    main()
