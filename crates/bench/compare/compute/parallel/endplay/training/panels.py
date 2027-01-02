"""Split the development boards, solve one new stage, or audit frozen panel files.

Only the .txt files go to the search worker. The .tsv files hold all labels.
Offline checks replay histories and bind labels to the original result digest.
The verify command can also rerun the solver with --compare.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import source
else:
    import source

STAGES = ("validation", "blind")
TRAINING_SEED = 61669118
HEADER = b"root\taction\twdl\n"
require = source.require


def parameters(count, seed):
    require(type(count) is int and 0 < count <= sys.maxsize, "invalid root count")
    require(type(seed) is int and 0 < seed < 1 << 64, "expected positive u64 seed")
    require(seed != TRAINING_SEED, "training seed reused")


def development(inputs):
    raw = source.checked(
        (inputs / "development.txt").read_bytes(),
        source.FILES["development.txt"],
        "development.txt",
    )
    excluded = source.load_exclude(inputs / "exclude.txt")
    roots = [tuple(map(int, row.split())) for row in raw.splitlines()]
    require(len(roots) == 256, "development count")
    a, b = roots[:128], roots[128:]
    keys = source.check_roots(a, set())
    keys.update(source.check_roots(b, keys))
    require(keys <= excluded, "development missing from exclusions")
    return {"dev-a.txt": source.lines(a), "dev-b.txt": source.lines(b)}, excluded


def solve(compare, count, seed):
    parameters(count, seed)
    # The generator also writes a midgame file. Neither file is published here.
    with TemporaryDirectory() as scratch:
        subprocess.run(
            [compare, "positions", scratch, str(count), str(seed)], check=True
        )
        return (Path(scratch) / "endgames-14.json").read_bytes()


def panel(stage, raw, count, seed, excluded):
    """Accept the exact first count from the generator or stop on any overlap."""
    parameters(count, seed)
    require(stage in STAGES, "unknown panel stage")
    rows = json.loads(raw)
    require(isinstance(rows, list) and len(rows) == count, "wrong panel size")
    require(
        raw == source.compact(rows)
        and all(set(row) == {"moves", "values"} for row in rows),
        "noncanonical generator output",
    )
    roots = [source.position(row) for row in rows]
    require(
        all(root[3] == 0 for root in roots), "the last placement must reach 14 empties"
    )
    keys = source.check_roots(roots, excluded)
    meta = {
        "stage": stage,
        "count": count,
        "seed": seed,
        "moves": [row["moves"] for row in rows],
        "positions_sha256": hashlib.sha256(raw).hexdigest(),
    }
    labels = "".join(
        f"{i}\t{action}\t{score}\n"
        for i, row in enumerate(rows)
        for action, score in row["values"]
    )
    return {
        f"{stage}.txt": source.lines(roots),
        f"{stage}.tsv": HEADER + labels.encode("ascii"),
        f"{stage}.json": source.compact(meta) + b"\n",
    }, keys


def audit(output, stage, excluded, expected=None, compare=None):
    meta = json.loads((output / f"{stage}.json").read_bytes())
    count, seed = meta["count"], meta["seed"]
    parameters(count, seed)
    require(expected is None or (count, seed) == tuple(expected), "stage count or seed")
    require(len(meta["moves"]) == count, "wrong history count")
    rows = [{"moves": moves, "values": []} for moves in meta["moves"]]
    labels = (output / f"{stage}.tsv").read_bytes()
    require(labels.startswith(HEADER), "bad label header")
    for line in labels[len(HEADER) :].splitlines():
        index, action, score = map(int, line.split(b"\t"))
        require(0 <= index < count, "label root out of range")
        rows[index]["values"].append([action, score])
    raw = source.checked(source.compact(rows), meta["positions_sha256"], stage)
    files, keys = panel(stage, raw, count, seed, excluded)
    match(output, files)
    if compare is not None:
        require(solve(compare, count, seed) == raw, "solver replay differs")
    return keys, seed


def match(output, files):
    for name, data in files.items():
        require((output / name).read_bytes() == data, f"{name} mismatch")


def write(output, files):
    output.mkdir(parents=True, exist_ok=True)
    require(not any((output / name).exists() for name in files), "stage already exists")
    for name, data in files.items():
        with (output / name).open("xb") as f:
            f.write(data)


def generate(inputs, output, stage, count, seed, compare):
    parameters(count, seed)
    dev, excluded = development(inputs)
    match(output, dev)
    if stage == "blind":
        keys, prior = audit(output, "validation", excluded)
        require(seed != prior, "validation seed reused")
        excluded.update(keys)
    require(stage in STAGES, "unknown panel stage")
    require(
        not any((output / f"{stage}.{ext}").exists() for ext in ("json", "txt", "tsv")),
        "stage already exists",
    )
    raw = solve(compare, count, seed)
    files, _ = panel(stage, raw, count, seed, excluded)
    write(output, files)


def verify(inputs, output, validation=None, blind=None, compare=None):
    """Check the two development groups and each requested stage in sequence."""
    if blind is not None:
        require(validation is not None, "blind requires validation")
        require(blind[1] != validation[1], "validation seed reused")
    dev, excluded = development(inputs)
    match(output, dev)
    for stage, expected in zip(STAGES, (validation, blind), strict=True):
        if expected is not None:
            parameters(*expected)
            keys, _ = audit(output, stage, excluded, expected, compare)
            excluded.update(keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("development", "generate", "verify"):
        sub = commands.add_parser(name)
        sub.add_argument("inputs", type=Path)
        sub.add_argument("output", type=Path)
        if name == "generate":
            sub.add_argument("stage", choices=STAGES)
            sub.add_argument("count", type=int)
            sub.add_argument("seed", type=int)
        if name == "verify":
            for stage in STAGES:
                sub.add_argument(
                    f"--{stage}", type=int, nargs=2, metavar=("COUNT", "SEED")
                )
        if name != "development":
            sub.add_argument("--compare", type=Path, required=name == "generate")
    args = parser.parse_args()
    if args.command == "development":
        write(args.output, development(args.inputs)[0])
    elif args.command == "generate":
        generate(
            args.inputs, args.output, args.stage, args.count, args.seed, args.compare
        )
    else:
        verify(args.inputs, args.output, args.validation, args.blind, args.compare)


if __name__ == "__main__":
    main()
