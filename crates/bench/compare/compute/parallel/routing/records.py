"""Read all paired draws in their registered order. Raw records live outside Git."""

import hashlib
import math
import struct
from pathlib import Path
from typing import NamedTuple

from pooled import REPEATS, design

HERE = Path(__file__).resolve().parent
LOCK = "9b30db8f3b4e564ba9275e72d0baaf8ad6e5fe76735f787e2971d49edae0a7e8"
EXTRA = "32260337ee408cfb06092b8a96723de7999c7fa89887aaf5fa9a467716984a3a"
ROW = struct.Struct("<HHHB15d")


def seed():
    # Reconstruct both registrations before copyediting. The source lock
    # separately authenticates the published versions, including punctuation.
    text = (HERE / "protocol.md").read_bytes().replace(b", and ", b" and ")
    original = text.replace(b"| Score |", b"| Score f |").replace(
        b"n > 1 and the exact reversal", b"n > 1, and the exact reversal"
    )
    extra = (HERE / "controls.md").read_bytes().replace(b", and ", b" and ")
    if hashlib.sha256(extra).hexdigest() != EXTRA:
        raise ValueError("unexpected controls")
    h = hashlib.sha256(original)
    if h.hexdigest() != LOCK:
        raise ValueError("unexpected protocol")
    return int.from_bytes(h.digest()[:8], "little")


class Trace(NamedTuple):
    empty: int
    extra: int
    single: int
    missed: int
    scores: tuple
    ess: tuple
    mass: tuple


def decode(data, law, b, m):
    if len(data) != ROW.size:
        raise ValueError("incomplete trial")
    empty, extra, single, missed, *values = ROW.unpack(data)
    n = b // m
    scores = tuple(values[::3])
    ess = tuple(values[1::3])
    mass = tuple(values[2::3])
    if not (
        empty < n
        and empty * m <= extra <= empty * m + (n - empty - 1) * (m - 1)
        and b - m - extra <= single <= b - m
        and missed < 2
    ):
        raise ValueError("inconsistent work")
    if not (
        all(0 <= s <= 1 for s in scores)
        and all(1 - 1e-9 <= e <= n + 1e-9 for e in ess)
        and ess[-1] == 1
        and all(math.isfinite(z) and z > 0 for z in mass)
    ):
        raise ValueError("invalid policy")
    if law.sides:
        if any((s == 0) != bool(missed) for s in scores[:-1]):
            raise ValueError("wrong region")
        if scores[-1] not in (0, 1) or (missed and scores[-1]):
            raise ValueError("wrong first region")
    elif (missed and (max(scores) > 0.5 + 1e-12 or scores[-1] >= 0.5)) or (
        not missed and n == 1 and scores[-1] < 0.5
    ):
        raise ValueError("missed coordinate")
    if n == 1 and (len(set(scores)) != 1 or mass[1] != mass[4]):
        raise ValueError("single-label mismatch")
    return Trace(empty, extra, single, missed, scores, ess, mass)


def trials(path):
    with path.open("rb") as stream:
        if stream.read(16) != b"ROUTES01" + seed().to_bytes(8, "little"):
            raise ValueError("wrong batch key")
        for law, rate, b, m in design():
            rows = [decode(stream.read(ROW.size), law, b, m) for _ in range(REPEATS)]
            yield law, rate, b, m, rows
        if stream.read(1):
            raise ValueError("unregistered trials")
