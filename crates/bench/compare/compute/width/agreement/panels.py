"""Rebuild each world and verify every legal action with an independent solver."""

import atexit
import hashlib
import subprocess
import sys
from contextlib import ExitStack
from fractions import Fraction
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

WIDTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIDTH))
try:
    from oracle import Stream
finally:
    sys.path.pop(0)

_SESSION = ExitStack()


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


@cache
def _oracle():
    directory = Path(_SESSION.enter_context(TemporaryDirectory(prefix="agreement-")))
    source = (WIDTH / "endgame/oracle.rs").read_bytes()
    _check(
        hashlib.sha256(source).hexdigest()
        == "025e097fed95e5769799f2a771ed8df37fa82392c837c6b846979c9e9e6afd49",
        "unexpected oracle",
    )
    # Keep the independent game rules and alpha-beta windows unchanged.
    program = source.replace(b"(8..=10)", b"(12..=12)").replace(
        b"    }\n    out.flush()\n", b"        out.flush()?;\n    }\n    out.flush()\n"
    )
    _check(
        program.count(b"(12..=12)") == 1 and program.count(b"out.flush()?;") == 1,
        "oracle patch",
    )
    (directory / "oracle.rs").write_bytes(program)
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "oracle.rs"], cwd=directory, check=True
    )
    return _SESSION.enter_context(
        subprocess.Popen(
            [str(directory / "oracle")],
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="ascii",
        )
    )


@atexit.register
def close():
    """Close the input pipe, wait for the solver, and discard the temporary build."""
    _oracle.cache_clear()
    _SESSION.close()


def _opening(seed):
    # A 10 by 10 array provides a border around the board. Work in absolute colors.
    squares = [11 + 10 * (i // 8) + i % 8 for i in range(64)]
    stream = Stream(seed)
    while True:
        cells = [0] * 100
        cells[45] = cells[54] = 1
        cells[44] = cells[55] = -1
        path = []
        turn, empty, passed = 1, 60, 0
        while passed < 2:
            legal = {}
            for a, start in enumerate(squares):
                if cells[start]:
                    continue
                captures = []
                for step in (-11, -10, -9, -1, 1, 9, 10, 11):
                    j = start + step
                    while cells[j] == -turn:
                        j += step
                    if cells[j] == turn:
                        captures.extend(range(start + step, j, step))
                if captures:
                    legal[a] = captures
            if empty == 12:
                if len(legal) >= 2:
                    return ",".join(path)
                break
            word = stream.next()
            if legal:
                move = list(legal)[word % len(legal)]
                cells[squares[move]] = turn
                for index in legal[move]:
                    cells[index] = turn
                empty -= 1
                passed = 0
            else:
                move = 64
                passed += 1
            path.append(str(move))
            turn = -turn


def _board(seed, description):
    path = _opening(seed)
    process = _oracle()
    process.stdin.write(f"{seed}\t{path}\n")
    process.stdin.flush()
    response = process.stdout.readline()
    _check(response.endswith("\n"), "missing oracle result")
    key, own, opp, length, labels = response.rstrip("\n").split("\t")
    _check(key == str(seed) and int(length) == len(path.split(",")), "oracle path")
    _check(
        description == f"G|{seed}|{path}|{own}|{opp}|{labels}", "game labels or origin"
    )
    return {
        int(a): float(q) for a, q in (pair.split(":") for pair in labels.split(","))
    }


@cache
def _market(seed):
    stream = Stream(seed)
    change = 2 + stream.next() % 3
    shift = (-3, 3)[stream.next() % 2]
    shock = 1 + stream.next() % 2
    old, new = 12 + stream.next() % 4, 1 + stream.next() % 4
    terms = f"{change},{shift},{shock},{old},{new}"
    gamma, fee = Fraction(7, 8), Fraction(1, 32)

    def price(t, high):
        base = 8 if t < change else 8 + shift
        return Fraction(base + (shock if high else -shock), 16)

    # Set a terminal inventory value directly. The worker instead adds it to the last reward.
    states = [(e, z) for e in range(4) for z in (0, 1)]
    values = {(e, z): e * (price(6, z) - fee) for e, z in states}
    for t in reversed(range(6)):
        p = Fraction(old if t + 1 < change else new, 16)
        rows = {}
        for e, z in states:
            row = {}
            for a, d in enumerate((0, 1, -1)):
                if 0 <= e + d <= 3:
                    later = p * values[e + d, z] + (1 - p) * values[e + d, 1 - z]
                    row[a] = gamma * later - d * price(t, z) - abs(d) * fee
            rows[e, z] = row
        values = {s: max(q.values()) for s, q in rows.items()}
    return terms, [rows[s] for s in states]


def verify(market: bool, seed: int, slot: int, description: str) -> dict[int, float]:
    """Check origin, root identity, legal support, and all action values in natural units."""
    try:
        _check(0 <= seed < 2**64 and 0 <= slot < (8 if market else 1), "seed or slot")
        _check(
            description.isascii()
            and len(description.split()) == 1
            and description.strip() == description,
            "description",
        )
        if not market:
            return _board(seed, description)
        terms, rows = _market(seed)
        prefix = f"S|{seed}|{slot}|{terms}|"
        _check(description.startswith(prefix), "storage parameters")
        pairs = description[len(prefix) :].split(",")
        scores = rows[slot]
        for (a, q), pair in zip(scores.items(), pairs, strict=True):
            token, value = pair.split(":")
            _check(
                token == str(a) and float(value) == q, "storage legal action or label"
            )
        return {a: float(q) for a, q in scores.items()}
    except BaseException:
        close()
        raise
