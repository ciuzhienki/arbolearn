"""Validate the entire paired stream before using any clocks."""

import hashlib
import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

from games import check_game
from plan import MASK, jobs, mix, seeds

THREE_TENTHS = int.from_bytes(struct.pack(">d", 0.3), "big")
replay_game = lru_cache(maxsize=2048)(check_game)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def number(token):
    require(
        token.isascii() and token.isdecimal() and token == str(int(token)), "integer"
    )
    return int(token)


class Result(NamedTuple):
    moves: bytes
    score: int
    aux: int
    rows: int
    visits: int
    nodes: int

    def common(self):
        return self.moves, self.score, self[3:]


def read_result(case, budget, tokens):
    moves = bytes.fromhex(tokens[0])
    require(moves.hex() == tokens[0] and 0 < len(moves) <= 128, "move encoding")
    row = Result(moves, *map(number, tokens[1:]))
    if case < 4:
        replay_game(case, moves, row.score)
        require(row.aux == 0, "unused coordinate")
        require(
            len(moves) <= row.rows <= row.nodes <= len(moves) + row.visits
            and row.visits <= len(moves) * budget,
            "search work",
        )
    else:
        require(len(moves) == 1 and moves[0] < 16, "model action")
        require((row.rows, row.visits, row.nodes) == (16, 32, 17), "model work")
        require(row.score <= MASK and row.aux <= MASK, "coordinate bits")
        score, aux = struct.unpack(">dd", struct.pack(">QQ", row.score, row.aux))
        require(math.isfinite(score) and abs(score) <= 7.5 / 16, "mover")
        require(row.aux == 0 if case == 4 else abs(aux - 0.3) < 1e-14, "payment")
    return row


def difference(a, b):
    return (a.moves != b.moves, a.score != b.score, a.aux != b.aux, a[3:] != b[3:])


def changed(rows):
    return tuple(map(sum, zip(*(difference(a, b) for a, b in rows), strict=True)))


@dataclass
class Window:
    baseline: int
    candidate: int
    pairs: list

    @property
    def ratio(self):
        return self.candidate / self.baseline


def window(it, mode, seed, games, case, digest):
    header = next(it, "").split("\t")
    budget = 8 if case < 2 else 32
    draws = seeds(seed, case, games)
    order = mix(seed ^ case ^ 0x2019124797131213) & 1
    prefix = ["T", mode, seed, case, budget, len(draws), order]
    require(len(header) == 15 and header[:7] == list(map(str, prefix)), "window header")
    x, y, z, w = map(number, header[7:11])
    require(min(x, y, z, w) > 0, "empty clock")
    totals = [x + w, y + z]
    pairs = []
    for index, draw in enumerate(draws):
        line = next(it, "")
        fields = line.split("\t")
        require(
            len(fields) == 16 and fields[:4] == ["D", str(case), str(index), str(draw)],
            "draw",
        )
        a, b = (read_result(case, budget, fields[j : j + 6]) for j in (4, 10))
        if mode == "sham":
            require(a == b, "self-comparison")
        if case >= 4:
            require(a.common() == b.common(), "changed single-root decision")
            if mode == "clock" and case == 5:
                require(b.aux == THREE_TENTHS, "changed constant")
        pairs.append((a, b))
        digest.update((line + "\n").encode())
    require(changed(pairs) == tuple(map(number, header[11:])), "difference count")
    return Window(totals[order], totals[1 - order], pairs)


def decode(raw):
    require(raw.endswith(b"\n") and b"\r" not in raw, "line endings")
    lines = iter(raw.decode("ascii").split("\n")[:-1])
    digest = hashlib.sha256()
    data = {}
    for _, mode, seed, games in jobs():
        cells = {}
        for case in sorted(range(6), key=lambda c: mix(seed ^ c)):
            cells[case] = window(lines, mode, seed, games, case, digest)
        for scalar, vector in zip(cells[4].pairs, cells[5].pairs, strict=True):
            require(scalar[0].common() == vector[0].common(), "changed dimensions")
        group = data.setdefault(seed, {})
        group[mode] = cells
        if len(group) == 2:
            for case in cells:
                a, b = (group[m][case] for m in ("sham", "clock"))
                require(
                    all(x[0] == y[0] for x, y in zip(a.pairs, b.pairs, strict=True)),
                    "reference mismatch",
                )
    require(next(lines, None) is None, "trailing input")
    return data, digest.hexdigest()
