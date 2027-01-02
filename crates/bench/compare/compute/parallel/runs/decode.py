"""Decode an ordered pair of CPU measurements. Replay the lake from the eleven labels."""

import sys
from pathlib import Path
from typing import NamedTuple

# Reuse the independent exact-integer sampler from the native trajectory study.
SOURCE = Path("crates/bench/compare/compute/parallel/rejoin")
ORACLE = next(
    p / SOURCE
    for p in Path(__file__).resolve().parents
    if (p / SOURCE / "oracle.py").is_file()
)
sys.path.insert(0, str(ORACLE))
from oracle import MAP, MASK, Stream, transition

sys.path.pop(0)

LIVE = tuple(i for i, x in enumerate(MAP) if x not in "HG")
WIDE = (
    ("one", 32),
    ("pairs", 32),
    ("cycle", 32),
    ("unique", 32),
    ("mask", 32),
    ("late", 2),
    ("unique", 2),
    ("rare", 2),
    ("tiny", 2),
    ("narrow8", 2),
    ("narrow64", 2),
)
GRID = (("teacher", 32), ("lookup", 32), *WIDE)
PANELS = "abcdefgh"
ORDERS = ("ab", "ba")
BLOCK = "XXYYXXXXXYYYYYYXXY"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


class Trial(NamedTuple):
    words: int
    report: str
    pattern: int
    times: tuple


class Panel(NamedTuple):
    first: int
    pattern: int
    order: str
    model: tuple
    pack: dict
    waves: tuple
    labels: tuple
    missing: tuple
    roots: dict
    trials: dict

    def total_ns(self):
        timing = sum(sum(clock) for c in self.trials.values() for clock in c.times)
        return timing + sum(self.model) + sum(sum(pair) for pair in self.pack.values())


def replay(first, labels):
    """Reproduce both episode forks and exact direction draws. No model search."""

    def lane(seed):
        reset = Stream(seed)
        cell = None
        for _ in range(128):
            if cell is None:
                episode = Stream(reset.word())
                dynamics = Stream(episode.word())
                cell = elapsed = 0
            action = labels[cell]
            after, goal, terminal, _ = transition(1, cell, action, dynamics)
            elapsed += 1
            end = 1 if terminal else 2 if elapsed == 100 else 0
            yield cell, action, end, goal
            cell = None if end else after

    def encode(batch):
        states, actions, ends, goals = zip(*batch, strict=True)
        return (
            *("".join(f"{x:x}" for x in column) for column in (states, actions, ends)),
            f"{sum(g << (7 - i) for i, g in enumerate(goals)):02x}",
        )

    return tuple(
        encode(batch)
        for batch in zip(*(lane(first + i) for i in range(8)), strict=True)
    )


def layout(first):
    wide = list(WIDE)
    Stream(first ^ 0xB7C4389F17B2EF52).shuffle(wide)
    ids = list(range(256))
    Stream(first ^ 0xA111FEDC324570DE).shuffle(ids)
    return {
        k: tuple(
            {
                "one": ids[:1] * 64,
                "mask": ids[:1] * 64,
                "cycle": ids[:32] * 2,
                "pairs": [x for x in ids[:32] for _ in range(2)],
                "unique": ids[:64],
                "rare": ids[:63] + ids[62:63],
                "tiny": ids[:8],
                "late": ids[:32] + ids[:31] + ids[32:33],
                "narrow8": ids[:8],
                "narrow64": ids[:64],
            }[k[0]]
        )
        for k in wide
    }


def repetitions(key):
    name, budget = key
    return 1 if budget != 2 else 8 if name in ("tiny", "narrow8") else 2


def sequence(pattern, key):
    rev = BLOCK.translate(str.maketrans("XY", "YX"))
    return "XY" + "".join(
        rev + BLOCK if (pattern >> i) & 1 else BLOCK + rev
        for i in range(repetitions(key))
    )


def parse(raw: bytes, first: int, pattern: int, order: str) -> Panel:
    require(
        0 <= first <= MASK - 7 and 0 <= pattern <= MASK and order in ORDERS,
        "panel parameters",
    )
    require(raw.endswith(b"\n") and b"\r" not in raw, "unfinished record")
    rows = iter(raw.decode("ascii").splitlines())

    def read(*prefix):
        row = next(rows, "").split("\t")
        require(row[: len(prefix)] == list(map(str, prefix)), f"record {prefix}")
        return row[len(prefix) :]

    def numbers(row, n):
        require(
            len(row) == n and all(x.isdecimal() and x == str(int(x)) for x in row),
            "numeric fields",
        )
        return tuple(map(int, row))

    def same(fields, expected):
        require(fields == list(map(str, expected)), "record contents")

    def ids(states):
        return ",".join(map(str, states))

    pack, trials = {}, {}

    def setup(name):
        pair = numbers(read("pack", name), 2)
        require(min(pair) > 0, "packing")
        pack[name] = pair[:: 1 if order == "ab" else -1]

    def trial(key, bits, rows=None):
        n, digest = read("report", *key, bits)
        require(
            len(digest) == 16 and f"{int(digest, 16):016x}" == digest, "report digest"
        )
        (words,) = numbers([n], 1)
        clocks = []
        for i, arm in enumerate(sequence(bits, key)):
            t = numbers(read("time", *key, i, arm), 4)
            require(t[1] > 0 and (rows is None or t[0] == t[2] == 0), "phase clock")
            clocks.append(t)
        if rows is not None:
            width = 4 if key[0].startswith("narrow") else 32
            require(words == (5 + 4 * width) * rows, "report shape")
        trials[key] = Trial(words, digest, bits, tuple(clocks))

    same(read("panel", 3, first, pattern), [])
    a, b, states = read("model")
    model = numbers([a, b], 2)
    require(min(model) > 0 and states == ids(LIVE), "lake model")
    setup("teacher")
    trial(GRID[0], pattern)
    encoded = tuple(tuple(read("wave", i)) for i in range(128))
    labels = {s: numbers(read("label", s), 1)[0] for s in LIVE}
    require(
        max(labels.values()) < 4 and encoded == replay(first, labels),
        "native trajectory",
    )
    waves = tuple(tuple(int(x, 16) for x in row[0]) for row in encoded)
    missing = tuple(sorted(set(LIVE).difference(*waves)))
    same(read("missing"), [ids(missing)])
    setup("lookup")
    trial(GRID[1], pattern)
    terminals = sum(row[2].count("1") for row in encoded)
    require(
        trials[GRID[0]][:2] == trials[GRID[1]][:2]
        and trials[GRID[0]].words == 31920 - 4 * terminals,
        "cache mismatch",
    )
    setup("wide")
    setup("narrow")
    roots = layout(first)
    for i, (key, states) in enumerate(roots.items(), 1):
        same(read("roots", *key), [ids(states)])
        bits = ((pattern >> i) | (pattern << (64 - i))) & MASK
        trial(key, bits, len(states))
    require(next(rows, None) is None, "extra worker output")
    return Panel(
        first,
        pattern,
        order,
        model,
        pack,
        waves,
        tuple(labels.values()),
        missing,
        roots,
        trials,
    )
