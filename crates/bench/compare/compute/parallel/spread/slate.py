"""Registered inputs for synchronized row traversal on one CUDA device."""

import hashlib
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
TOP = HERE.parents[5]
PANELS = ("validation", "a", "b")
ROUNDS = 24
ARMS = (64, 63, 32, 8, 4, 0)
PATHS = ("play", "labels", "value", "rank", "fresh")
CALLS = {
    "play": 1,
    "planes": 1,
    "labels": 1,
    "value": 1,
    "rank": 3,
    "empirical": 1,
    "query": 1,
    "after": 0,
    "cross": 8,
    "recover": 5,
    "fresh": 2,
}
HEADER = [
    "case",
    "task",
    "index",
    "arm",
    "ns",
    "calls",
    "rows",
    "sm",
    "grid",
    "threads",
    "words",
    "checksum",
    "bytes",
    "visits",
    "expansions",
]

# Each name binds the row count, alphabet, visit ceiling, precision, and pattern.
PRIMARY = {
    "Piles": (60, 2, 1024, "f64", "piles"),
    "Draw": (73, 4, 48, "f64", "mixed"),
    "Wind": (181, 8, 64, "f32", "chance"),
    "Fan": (267, 32, 64, "f64", "mixed"),
}
GUARDS = {
    "Single": (1, 4, 64, "f64", "mixed"),
    "Edge": (61, 4, 48, "f64", "mixed"),
    "Copies": (257, 16, 48, "f32", "same"),
    "Wide": (1025, 32, 32, "f64", "mixed"),
    "Full": (4097, 4, 16, "f32", "mixed"),
    "Mask": (513, 128, 8, "f64", "sparse"),
    "Shuffle": (60, 2, 1024, "f64", "shuffle"),
    "Short": (193, 4, 16, "f32", "one"),
}
CASES = {**PRIMARY, **GUARDS}
STRESS = (
    2,
    3,
    7,
    15,
    16,
    17,
    31,
    32,
    33,
    59,
    60,
    61,
    63,
    64,
    65,
    119,
    120,
    121,
    179,
    180,
    181,
    239,
    240,
    241,
    959,
    960,
    961,
    1859,
    1860,
    1861,
    1919,
    1920,
    1921,
    2051,
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(key, *args):
    return int(digest("|".join(map(str, (key, *args))).encode())[:16], 16)


def secrets(path, *, early=False):
    hashes = (HERE / "commitments.sha256").read_text().splitlines()
    keys = path.read_text().splitlines()
    require(len(hashes) == len(PANELS), "incomplete commitments")
    panels = PANELS[:1] if early and len(keys) == 1 else PANELS
    require(len(keys) == len(panels), "incomplete keys")
    for name, key, entry in zip(panels, keys, hashes[: len(panels)], strict=True):
        require(
            len(key) == 64 and entry == f"{digest(key.encode())}  {name}",
            f"wrong key {name}",
        )
    return dict(zip(panels, keys, strict=True))


def verify():
    for line in (HERE / "sources.sha256").read_text().splitlines():
        expected, file = line.split("  ", 1)
        target = TOP / file
        require(
            not target.is_symlink() and digest(target.read_bytes()) == expected,
            f"changed source {file}",
        )


class Job(NamedTuple):
    name: str
    mode: str
    seed: int
    shape: tuple
    arms: tuple

    def line(self):
        return (
            " ".join(
                map(
                    str,
                    (
                        self.name,
                        self.mode,
                        self.seed,
                        *self.shape,
                        ",".join(map(str, self.arms)),
                    ),
                )
            )
            + "\n"
        )

    def tasks(self):
        names = list(CALLS if self.mode == "check" else PATHS)
        if self.shape[-1] == "one":
            names = [t for t in names if t in ("play", "planes", "fresh")]
        if self.shape[0] == 1 and "recover" in names:
            names.remove("recover")
        if self.mode in ("cold", "trace"):
            names.remove("fresh")
        return names


def panel(key, blocks=ROUNDS):
    for block in range(blocks):
        for name in sorted(CASES, key=lambda n: number(key, "case", block, n)):
            arms = tuple(sorted(ARMS, key=lambda a: number(key, "arm", block, name, a)))
            yield Job(
                f"{block:02d}-{name}",
                "warm",
                number(key, "table", block, name),
                CASES[name],
                arms + arms[::-1],
            )


def checks(key):
    for name, shape in CASES.items():
        yield Job(name, "check", number(key, "entry", name), shape, (64, 0, 4, 8, 32))
    patterns = ("mixed", "sparse", "chance", "same")
    for i, n in enumerate(STRESS):
        pattern = patterns[i % len(patterns)]
        for prec in ("f32", "f64"):
            shape = (n, 7 + 4 * (i % 3), 9 + 2 * (i % 5), prec, pattern)
            yield Job(
                f"tail{n}-{prec}", "check", number(key, "tail", n), shape, (0, 64)
            )


def trace(key):
    for arm in (0, 64):
        for n in (1, 185, 2017):
            yield Job(
                f"trace{arm}-{n}",
                "trace",
                number(key, "trace", n),
                (n, 4, 16, "f64", "mixed"),
                (arm, arm),
            )


def cold(key):
    for i, order in enumerate(((64, 0), (0, 64), (0, 64), (64, 0))):
        for arm in order:
            yield Job(
                f"first{i}-{arm}",
                "cold",
                number(key, "first", i),
                CASES["Draw"],
                (arm, arm, arm),
            )
