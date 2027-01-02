"""Post hoc Dots and Boxes breakdown for zero and four votes against one.

The score is the mover's final number of boxes under optimal continuation.
The first five groups overlap. The last four partition pairs with a capture available. Board counts are distinct within each row. T denotes one vote.
"""

import argparse
import gzip
import hashlib
from collections import Counter
from itertools import product
from pathlib import Path

SIZES = {"selection": 32, "screen": 128}
SHARDS = 4
METHODS = ("T16", "W16", "M16")
SETTINGS = tuple(product((0, 1), (0, 1), (64, 256)))
SEVERE = 3
GROUPS = [
    "all",
    "uniform",
    "informed",
    "available",
    "unavailable",
    "both",
    "T_only",
    "candidate_only",
    "neither",
]
FIELDS = [
    "pairs",
    "changed",
    "T_captures",
    "captures",
    "T_hits",
    "hits",
    "worse",
    "better",
    "severe_losses",
    "severe_gains",
    "box_delta",
]


def checked(directory, manifest):
    """Verify both panels before decompressing any record."""
    expected = {f"{s}-{i}.tsv.gz" for s in SIZES for i in range(SHARDS)}
    files = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if name not in expected or name in files:
            raise ValueError(f"unexpected or duplicate file {name}")
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"wrong digest for {name}")
        files[name] = data
    if set(files) != expected:
        raise ValueError("incomplete digest list")
    return files


def board(description):
    family, _, mask, _, _, raw = description.split("|")
    occupied = int(mask)
    scores = {int(a): int(q) for a, q in (s.split(":") for s in raw.split(","))}
    legal = ((1 << 24) - 1) ^ occupied
    if (
        family != "D"
        or not 0 <= occupied < 1 << 24
        or occupied.bit_count() != 8
        or len(raw.split(",")) != 16
        or set(scores) != {e for e in range(24) if legal & (1 << e)}
        or not all(0 <= q <= 9 for q in scores.values())
    ):
        raise ValueError("invalid board or labels")
    captures = set()
    for row, col in product(range(3), repeat=2):
        top = 3 * row + col
        left = 12 + 4 * row + col
        missing = {top, top + 3, left, left + 1}.intersection(scores)
        if len(missing) == 1:
            captures.update(missing)
    return legal, captures, scores


def decisions(files, stage):
    """Pair the three policies within each board and input setting."""
    seen = set()
    required = set(product(SETTINGS, METHODS))
    for shard in range(SHARDS):
        data = gzip.decompress(files[f"{stage}-{shard}.tsv.gz"])
        index = None
        for line in data.decode("ascii").splitlines():
            fields = line.split("\t")
            if fields[0] == "B":
                index = int(fields[2]) if fields[1] == "D" else None
                plays = {}
            elif index is not None and fields[0] == "P" and fields[4] in METHODS:
                key = tuple(map(int, fields[1:4])), fields[4]
                if key in plays:
                    raise ValueError("duplicate decision")
                plays[key] = tuple(int(fields[j]) for j in (5, 9, 10))
            elif index is not None and fields[0] == "E":
                if index in seen or index % SHARDS != shard or set(plays) != required:
                    raise ValueError("duplicate, misplaced or incomplete board")
                seen.add(index)
                legal, captures, scores = board(fields[3])
                for action, admitted, tried in plays.values():
                    if action not in scores or admitted != legal or tried != legal:
                        raise ValueError("unexpected root support")
                for setting in SETTINGS:
                    actions = [plays[setting, m][0] for m in METHODS]
                    yield index, setting[0], captures, scores, actions
                index = None
    if seen != set(range(SIZES[stage])):
        raise ValueError("incomplete panel")


def report(records, stage, method):
    counts = {name: Counter() for name in GROUPS}
    boards = {name: set() for name in GROUPS}
    exact = set()
    for index, prior, captures, scores, actions in records:
        control, action = actions[0], actions[METHODS.index(method)]
        base, candidate = control in captures, action in captures
        best = max(scores.values())
        if captures == {e for e, q in scores.items() if q == best}:
            exact.add(index)
        names = ["all", "informed" if prior else "uniform"]
        if captures:
            group = ("neither", "candidate_only", "T_only", "both")[
                2 * base + candidate
            ]
            names.extend(("available", group))
        else:
            names.append("unavailable")
        delta = scores[action] - scores[control]
        for name in names:
            boards[name].add(index)
            counts[name].update(
                pairs=1,
                changed=action != control,
                T_captures=base,
                captures=candidate,
                T_hits=scores[control] == best,
                hits=scores[action] == best,
                worse=delta < 0,
                better=delta > 0,
                severe_losses=delta <= -SEVERE,
                severe_gains=delta >= SEVERE,
                box_delta=delta,
            )
    for group, totals in counts.items():
        indices = boards[group]
        prefix = (stage, method, group, len(indices), len(indices & exact))
        if indices:
            print(*prefix, *(int(totals[k]) for k in FIELDS), sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--records", type=Path, default=Path(__file__).with_name("records.sha256")
    )
    parser.add_argument("--stage", choices=SIZES, default="screen")
    args = parser.parse_args()
    records = list(decisions(checked(args.directory, args.records), args.stage))
    print(
        "stage",
        "method",
        "group",
        "boards",
        "capture_set_equals_optimal",
        *FIELDS,
        sep="\t",
    )
    for method in METHODS[1:]:
        report(records, args.stage, method)


if __name__ == "__main__":
    main()
