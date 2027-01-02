"""Extract the frozen Othello model and guard the evaluation split, using Python 3.11."""

import argparse
import hashlib
import json
import math
import struct
import sys
from collections.abc import Iterable
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[4] / "python"))
from panel_check import PASS, captures, replay_board, require

Board = tuple[int, int, int, int]  # mover's discs, opponent's discs, player, passes
Key = tuple[int, int]
PARAMETERS = 9 * 64 * (2 + 4 * 64) + 8 * 8 * 64 * (65 + 1)
RECORD = "442b310d575cc8edc465c9c2bbb2a79625909fdba31ab27131bdb1ccba9313a4"
CORPUS = "fb43fb54f958e6a923afd34ca14147ecb2a29518aadfd3d098dfb677d3f00ba3"
INITIAL = "317891a3a8daeffb3c03e09438cdef8f4a69d2f3a648b27a030eadd9f4b66280"
ORDERS = {
    "policy_batches": "5bce9cff660a1c9b08f1c7dd2b9aae151b834a0ae8a192cd1221c7f51abe82d9",
    "value_batches": "a76417b24f6952d6da94e020dd7379c05664f0a7f82a54c4b6cd266e79137919",
}
FILES = {
    "final.f32": "31022ab96aa1c78e29d2399aadb94eacf2e191f18a82cddfbda119c224a6d98e",
    "development.txt": "99dd1df1cf7f07131b0870ddf7dfebf7f0b2e7c91017afe311faaf5b7cb7751e",
    "exclude.txt": "e6a9067efdfd01754385e5da07c95dcbcd2ad1181941b8d4e76a57eff0d1fc23",
}


def checked(data, expected, name):
    digest = hashlib.sha256(data).hexdigest()
    require(digest == expected, f"{name} SHA-256 {digest}, expected {expected}")
    return data


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("ascii")


def view(i, transpose, reflect_x, reflect_y):
    r, c = divmod(i, 8)
    if transpose:
        r, c = c, r
    return 1 << (8 * (7 - r if reflect_y else r) + (7 - c if reflect_x else c))


D4 = [[view(i, code & 1, code & 2, code & 4) for i in range(64)] for code in range(8)]


def canonical(own, opp) -> Key:
    # Transform both planes together, preserving the mover's perspective.
    me = [i for i in range(64) if own >> i & 1]
    them = [i for i in range(64) if opp >> i & 1]
    return min((sum(t[i] for i in me), sum(t[i] for i in them)) for t in D4)


def children(root: Board) -> dict[int, Board]:
    own, opp, player, passes = root
    require(
        all(type(x) is int for x in root)
        and player in (0, 1)
        and passes in (0, 1)
        and 0 < own < 1 << 64
        and 0 < opp < 1 << 64
        and not own & opp
        and (own | opp).bit_count() == 50,
        "expected an active root with 14 empty squares",
    )
    cells = [((own >> i) & 1) - ((opp >> i) & 1) for i in range(64)]
    result = {}
    for move in range(64):
        if flipped := captures(cells, move, 1):
            mask = sum(1 << i for i in flipped)
            result[move] = (opp ^ mask, own | mask | (1 << move), 1 - player, 0)
    require(len(result) >= 2, "need two legal placements")
    return result


def position(row) -> Board:
    """Replay one solved position. Validate label coverage and domain, without solving."""
    moves, values = row["moves"], row["values"]
    cells, mover = replay_board(moves)
    own = sum(1 << i for i, v in enumerate(cells) if v == mover)
    opp = sum(1 << i for i, v in enumerate(cells) if v == -mover)
    root = own, opp, int(mover < 0), int(moves[-1:] == [PASS])
    require(
        [a for a, _ in values] == list(children(root))
        and all(type(a) is type(v) is int and -1 <= v <= 1 for a, v in values)
        and len({v for _, v in values}) >= 2,
        "expected distinct WDL scores covering all placements in order",
    )
    return root


def check_roots(roots: Iterable[Board], excluded: set[Key]) -> set[Key]:
    """Return this panel's keys. Children may coincide within the same panel."""
    seen, keys = set(), set()
    for root in roots:
        following = children(root)
        key = canonical(*root[:2])
        require(key not in seen, "repeated or symmetric root")
        seen.add(key)
        keys.add(key)
        keys.update(canonical(*s[:2]) for s in following.values())
    require(seen, "empty panel")
    require(keys.isdisjoint(excluded), "overlapping root or child across panels")
    return keys


def lines(rows):
    return "".join(" ".join(map(str, row)) + "\n" for row in rows).encode("ascii")


def load_exclude(path: Path) -> set[Key]:
    data = checked(path.read_bytes(), FILES["exclude.txt"], "exclude.txt")
    return {tuple(map(int, line.split())) for line in data.splitlines()}


def dataset(positions):
    checked(compact(positions), CORPUS, "positions")
    roots = [position(p) for p in positions]
    training, development = roots[:744], roots[744:]
    excluded = check_roots(training, set())
    excluded.update(check_roots(development, excluded))
    return {
        "development.txt": lines(development),
        "exclude.txt": lines(sorted(excluded)),
    }


def binary(weights):
    require(
        len(weights) == PARAMETERS
        and all(type(v) in (int, float) and math.isfinite(v) for v in weights),
        "invalid residual parameters",
    )
    return struct.pack(f"<{PARAMETERS}f", *weights)


def extract(raw, retrained=False):
    """Accept an archived run or verify the same inputs and final bytes in a new fit."""
    if not retrained:
        checked(raw, RECORD, "original record")
    record = json.loads(raw)
    for field, value in {
        "width": 64,
        "blocks": 2,
        "holdout": 256,
        "source": "children",
        "trainer": "cuDNN",
        "math": "winograd",
        "augmentation": "d4-cycle",
        "init_seed": 6801,
        "shuffle_seed": 1070451,
        "rate": 0.001,
        "epsilon": 1e-5,
    }.items():
        require(record[field] == value, f"unexpected {field}")
    for key, digest in ORDERS.items():
        checked(compact(record[key]), digest, key)
    checked(binary(record["weights"]), INITIAL, "initial weights")
    final = checked(binary(record["final"]), FILES["final.f32"], "final weights")
    return {"final.f32": final, **dataset(record["positions"])}


def verify(directory: Path):
    for name, digest in FILES.items():
        checked((directory / name).read_bytes(), digest, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("extract", "rebuild", "verify"):
        cmd = actions.add_parser(name)
        if name == "extract":
            cmd.add_argument("record", type=Path)
            cmd.add_argument(
                "--retrained",
                action="store_true",
                help="allow changed record bytes, still require identical model",
            )
        if name == "rebuild":
            cmd.add_argument("positions", type=Path)
        cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "extract":
        files = extract(args.record.read_bytes(), args.retrained)
    elif args.command == "rebuild":
        files = dataset(json.loads(args.positions.read_bytes()))
    else:
        verify(args.output)
        files = FILES
    if args.command != "verify":
        for name, data in files.items():
            checked(data, FILES[name], name)
        args.output.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            path = args.output / name
            if path.exists():
                checked(path.read_bytes(), FILES[name], name)
            else:
                with path.open("xb") as out:
                    out.write(data)
    for name in files:
        print(FILES[name], name)


if __name__ == "__main__":
    main()
