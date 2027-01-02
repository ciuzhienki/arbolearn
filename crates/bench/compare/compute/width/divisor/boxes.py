"""Reconstruct Dots and Boxes starts and solve for absolute box counts."""

import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from oracle import Stream
finally:
    sys.path.pop(0)

FACES = tuple(
    (3 * r + c, 3 * (r + 1) + c, 12 + 4 * r + c, 13 + 4 * r + c)
    for r in range(3)
    for c in range(3)
)


def _start(seed):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid boxes seed")
    rng = Stream(seed)
    unused = list(range(24))
    scores = [0, 0]
    mover = 0
    for _ in range(8):
        edge = unused.pop(rng.next() % len(unused))
        captures = sum(edge in f and not any(i in unused for i in f) for f in FACES)
        scores[mover] += captures
        if not captures:
            mover = 1 - mover
    return unused, mover, scores


def key(seed: int) -> int:
    """Treat any two paths with the same claimed edges as duplicates."""
    unused, _, _ = _start(seed)
    return (1 << 24) - 1 - sum(1 << i for i in unused)


def choices(seed: int, play_seed: int) -> tuple[int, int]:
    """Rebuild the first tied prior choice for each direct control."""
    if type(play_seed) is not int or not 0 <= play_seed < 2**64:
        raise ValueError("invalid boxes play seed")
    unused, mover, (x, y) = _start(seed)
    identity = ((key(seed) * 16 + x) * 16 + y) * 512 + 216 + mover
    Stream((2**64 - 1 - play_seed) ^ identity).shuffle(unused)
    open_faces = [set(f).intersection(unused) for f in FACES]

    def rank(edge):
        captures = sum(face == {edge} for face in open_faces)
        gifts = sum(edge in face and len(face) == 2 for face in open_faces)
        return captures if captures else -gifts

    return unused[0], max(unused, key=rank)


@cache
def _points(unused):
    # Count boxes still available, then maximize the number taken by the current player.
    faces = [sum(1 << i for i, a in enumerate(unused) if a in face) for face in FACES]
    size = 1 << len(unused)
    open_count = bytes(sum(bool(m & f) for f in faces) for m in range(size))
    best = bytearray(size)
    result = {}
    for mask in range(1, size):
        n = open_count[mask]
        highest = 0
        todo = mask
        while todo:
            bit = todo & -todo
            child = mask - bit
            gain = n - open_count[child]
            score = gain + best[child] if gain else n - best[child]
            highest = max(highest, score)
            if mask == size - 1:
                result[unused[bit.bit_length() - 1]] = score
            todo -= bit
        best[mask] = highest
    return result


def verify(seed: int, description: str) -> dict[int, float]:
    """Check the drawn edges, player, score history, legal actions, and exact labels."""
    unused, mover, scores = _start(seed)
    prefix = f"D|{seed}|{key(seed)}|{mover}|{scores[0]},{scores[1]}|"
    if not description.startswith(prefix):
        raise ValueError("boxes origin")
    values = {a: scores[mover] + v for a, v in _points(tuple(unused)).items()}
    if description != prefix + ",".join(f"{a}:{v}" for a, v in values.items()):
        raise ValueError("boxes actions or labels")
    return {a: float(v) for a, v in values.items()}


def close():
    """Release the small label cache after verification."""
    _points.cache_clear()


if __name__ == "__main__":
    from unittest import TestCase

    check = TestCase()
    fixture = (
        "D|77|983880|1|0,1|0:5,1:6,2:5,4:4,5:7,7:4,10:6,11:6,"
        "12:5,13:6,14:6,15:5,20:5,21:5,22:6,23:6"
    )
    check.assertEqual(key(77), 983880)
    check.assertEqual(choices(77, 32), (14, 5))
    check.assertEqual(len(verify(77, fixture)), 16)
    for bad in (fixture[:-1] + "5", fixture.replace("|1|", "|0|"), fixture + ",23:6"):
        with check.assertRaises(ValueError):
            verify(77, bad)
    close()
