"""Verify records and independently reproduce the development screens."""

import argparse
import hashlib
import lzma
from collections import defaultdict
from pathlib import Path

from build import HERE, ROOT, core
from collect import PANELS, inputs, map_code
from tables import Case, tables
from verify import Model, Reader, check_collapse, choose, parse, require

from search import ARMS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory(name):
    rows = (HERE / name).read_text().splitlines()
    entries = {file: h for h, file in (s.split("  ") for s in rows)}
    require(len(entries) == len(rows), f"duplicate {name}")
    return entries


def sources():
    required = {
        HERE / name
        for name in (
            "build.py",
            "search.py",
            "worker.rs",
            "core.sha256",
            "generated.sha256",
            "collect.py",
            "seeds.tsv",
            "protocol.md",
            "review.py",
            "tables.py",
            "verify.py",
        )
    }
    required.update(ROOT / name for name, _ in core(ROOT))
    entries = inventory("source.sha256")
    require(
        {str(p.relative_to(ROOT)) for p in required} == entries.keys(),
        "source inventory",
    )
    for name, expected in entries.items():
        require(
            digest((ROOT / name).read_bytes()) == expected, f"changed source {name}"
        )


def maps():
    protocol = (HERE / "protocol.md").read_text()
    seeds = {}
    seen = {digest(f"units:v1:pilot:{i}".encode())[:26] for i in range(64)}
    rows = (HERE / "seeds.tsv").read_text().splitlines()
    for name, line in zip(PANELS, rows, strict=True):
        panel, x = line.split("\t")
        salt = bytes.fromhex(x)
        require(
            panel == name
            and len(salt) == 32
            and f"{panel} uses `{digest(salt)}`" in protocol,
            "panel or commitment",
        )
        seeds[name] = salt
        for index in range(PANELS[name]):
            code = map_code(name, index, salt)
            require(code not in seen, "repeated map")
            seen.add(code)
    return seeds["develop"]


def read(records, equivalent=False):
    names = {"develop.tsv.xz", "develop-fresh.tsv.xz"}
    require(
        records.is_dir() and {p.name for p in records.iterdir()} == names,
        "missing or extra records",
    )
    files = inventory("records.sha256")
    streams = inventory("streams.sha256")
    require(
        files.keys() == names and streams.keys() == {x[:-3] for x in names},
        "record inventory",
    )
    for file in ("develop.tsv.xz", "develop-fresh.tsv.xz"):
        archive = (records / file).read_bytes()
        require(equivalent or digest(archive) == files[file], f"changed {file}")
        raw = lzma.decompress(archive)
        require(digest(raw) == streams[file[:-3]], f"changed records {file}")
        yield raw.decode("ascii").splitlines()


def checked(records, equivalent=False):
    salt = maps()
    original, active = read(records, equivalent)
    require(len(active) == len(original) * len(ARMS), "incomplete fresh searches")
    require(original == active[2 :: len(ARMS)], "one-vote records differ")
    groups = defaultdict(list)
    last = None
    for i, (query, native) in enumerate(
        zip(inputs("develop", salt), original, strict=True)
    ):
        name, index, code, actuator, stride, budget, *_ = query.split()
        key = name, index, actuator, stride, budget
        if (code, actuator, stride) != last:
            last = code, actuator, stride
            model = Model(code, actuator, int(stride))
        n = int(budget)
        fresh = {}
        steps = {}
        for j, arm in enumerate(ARMS):
            record = parse(active[len(ARMS) * i + j], key, arm)
            if fresh:
                require(record.one == fresh["zero"].one, "one step changed")
            steps[arm] = Reader(model, record.trace).check(record, n, arm)
            if model.wet and n == 8:
                check_collapse(model, record, arm)
            fresh[arm] = record
        live = parse(native, key, "raw")
        require(live == fresh["raw"], "native control")
        require(
            choose(model, live.values[2], live.scale) == live.played, "replay mismatch"
        )
        groups[actuator, int(stride), n].append(Case(model, live, fresh, steps))
    require(
        len(groups) == 8 and all(len(c) == 128 for c in groups.values()),
        "incomplete cells",
    )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument(
        "--recompressed",
        action="store_true",
        help="verify the complete decompressed streams after a fresh run",
    )
    args = parser.parse_args()
    try:
        sources()
        outputs = tables(checked(args.records, args.recompressed))
        if args.summaries:
            args.summaries.mkdir(parents=True)
        for name, text in outputs.items():
            if args.summaries:
                (args.summaries / name).write_bytes(text.encode())
            else:
                require((HERE / name).read_bytes() == text.encode(), f"changed {name}")
    except (OSError, EOFError, lzma.LZMAError, ValueError) as error:
        raise SystemExit(f"Units review failed. {error}") from error
    print("Verified the 128-map development screen. No validation or blind results.")


if __name__ == "__main__":
    main()
