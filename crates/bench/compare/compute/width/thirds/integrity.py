"""Validate the entire collection before reporting any held-out outcomes."""

import argparse
import gzip
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import collect as c
import oracle
from collect import digest, require

BASE = {
    "development.txt.gz",
    "validation.txt.gz",
    "selection.tsv",
    "frozen.json",
    "dev.json",
    "selected.json",
}
MORE = {"a.txt.gz", "b.txt.gz", "opened.json", "blind.json", "completed.json"}


def lock(out, dev, worker=None, library=None):
    require(not out.is_symlink() and out.is_dir(), "missing records")
    names = {p.name for p in out.iterdir()}
    require(names == (BASE if dev else BASE | MORE), "record inventory")
    for p in out.iterdir():
        require(p.is_file() and not p.is_symlink(), "invalid record")
    for line in (c.HERE / "integrity.sha256").read_text().splitlines():
        sha, name = line.split("  ")
        require(sha == digest(c.HERE / name), "changed checker or input manifest")
    c.stream_check()
    # At most ten slot bits and nine pull bits can vary under the XOR key.
    prefixes = set()
    for panel, size in c.SIZE.items():
        for task in c.WIDTHS:
            for index in range(size):
                seed = list(c.streams(panel, task, index))[1]
                prefix = seed & ~((1023 << 32) | 511)
                require(prefix not in prefixes, "possible draw stream overlap")
                prefixes.add(prefix)
    frozen = json.loads((out / "frozen.json").read_bytes())
    require(frozen["source"] == digest(c.HERE / "source.sha256"), "source manifest")
    if worker is not None:
        c.verify_sources()
        require(frozen == c.identity(worker, library), "compiled identity")
    else:
        c.verify_sources(c.HERE.parents[5])
    hashes = {
        p: digest(out / f"{p}.txt.gz")
        for p in c.SIZE
        if p in ("development", "validation")
    }
    selected = {
        "hashes": hashes.copy(),
        "frozen": digest(out / "frozen.json"),
        "selection": digest(out / "selection.tsv"),
    }
    require(
        json.loads((out / "selected.json").read_bytes()) == selected, "development lock"
    )
    if not dev:
        opened = {"selected": digest(out / "selected.json")}
        require(
            json.loads((out / "opened.json").read_bytes()) == opened, "opening lock"
        )
        hashes.update({p: digest(out / f"{p}.txt.gz") for p in ("a", "b")})
        completion = {"hashes": hashes, "opened": digest(out / "opened.json")}
        require(
            json.loads((out / "completed.json").read_bytes()) == completion,
            "completion lock",
        )
    for file, panels in (("dev", ("development", "validation")), ("blind", ("a", "b"))):
        if file == "blind" and dev:
            continue
        times = json.loads((out / f"{file}.json").read_bytes())
        require(set(times) == set(panels), "panel times")
        for row in times.values():
            units = {"worker_ns", "prepare_ns", "compress_write_ns"}
            require(
                set(row) == (units | {"selection_ns"} if file == "dev" else units),
                "cost fields",
            )
            require(
                all(type(x) is int and x > 0 for x in row.values()),
                "nonpositive timing",
            )
    return hashes


def tune(panel, totals, caps):
    next_caps = {}
    output = []
    for (task, budget), grid in caps.items():
        values = {k: totals[task, budget, k] / 64 for k in grid}
        kept = []
        rank = 0
        while values:
            rank += 1
            k = max(values, key=lambda k: (values[k], -k))
            value = values.pop(k)
            retain = int((panel == "development" and rank <= 3) or rank == 1)
            if retain:
                kept.append(k)
            output.append(
                f"{panel}\t{task}\t{budget}\t{k}\t64\t{float(value):.10f}\t{rank}\t{retain}\n"
            )
        next_caps[task, budget] = kept
    return next_caps, "".join(output)


def inspect(out, dev=False, worker=None, library=None, visit=None):
    hashes = lock(out, dev, worker, library)
    caps = {}
    for family, width in c.WIDTHS.items():
        caps[family, 64] = [4, 8, 16, 32, 64]
        caps[family, 512] = sorted(
            {4, 8, 16, 32, 64, 73, 128, min(256, width), min(512, width)}
        )
    output = c.SELECTION
    for panel in hashes:
        raw = gzip.decompress((out / f"{panel}.txt.gz").read_bytes())
        expected = ((task, i) for task in c.WIDTHS for i in range(c.SIZE[panel]))
        totals = defaultdict(Fraction)
        count = 0
        for key, rec in zip(expected, c.rows(raw), strict=True):
            task, index, _, den, _, values, decisions = rec
            require((task, index) == key, "duplicate, missing, or unordered root")
            histories = oracle.verify(panel, rec, caps)
            count += len(decisions)
            if panel in ("development", "validation"):
                for (b, name), (a, _, _, _) in decisions.items():
                    totals[task, b, int(name[1:])] += Fraction(values[a], den)
            if visit is not None:
                visit(panel, rec, histories, caps)
        if panel in ("development", "validation"):
            caps, part = tune(panel, totals, caps)
            output += part
            if panel == "validation":
                require(
                    output.encode() == (out / "selection.tsv").read_bytes(),
                    "independent selection",
                )
        print(f"{panel} verified {count} decisions", flush=True)
    require(hashes == lock(out, dev, worker, library), "changed during verification")
    return caps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    require(
        (args.worker is None) == (args.library is None),
        "supply both compiled files or neither",
    )
    inspect(args.records, args.dev, args.worker, args.library)
