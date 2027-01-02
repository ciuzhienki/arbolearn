"""Generate public Othello requests and count work independently of Rust."""

from functools import lru_cache
from hashlib import sha256

FULL = (1 << 64) - 1
CODES = ("sr", "sp", "su", "zr", "qr", "mr")


def walk(board):
    own, other, player, passes = board
    if passes == 2:
        return {}
    actions = {}
    for step in (-9, -8, -7, -1, 1, 7, 8, 9):
        horizontal = step if abs(step) == 1 else step - (8 if step > 0 else -8)
        mask = {-1: 0xFEFEFEFEFEFEFEFE, 0: FULL, 1: 0x7F7F7F7F7F7F7F7F}[horizontal]

        def shift(bits, clip=mask, size=step):
            return (
                ((bits & clip) << size) & FULL if size > 0 else (bits & clip) >> -size
            )

        reach = shift(own) & other
        while reach:
            step_out = shift(reach)
            empty = step_out & ~(own | other)
            while empty:
                square = empty & -empty
                a = square.bit_length() - 1
                captured = 0
                x = square
                while True:
                    x = x >> step if step > 0 else x << -step
                    if not x & other:
                        break
                    captured |= x
                actions[a] = actions.get(a, 0) | captured
                empty ^= square
            reach = step_out & other
    if not actions:
        return {64: (other, own, player ^ 1, passes + 1)}
    return {
        a: (other ^ flipped, own | flipped | (1 << a), player ^ 1, 0)
        for a, flipped in sorted(actions.items())
    }


def closure(roots):
    nodes = set(roots)
    pending = list(roots)
    while pending:
        for child in walk(pending.pop()).values():
            if child not in nodes:
                nodes.add(child)
                pending.append(child)
    return len(nodes)


@lru_cache(maxsize=16)
def positions(seed):
    roots = []
    serial = 0
    while len(roots) < 64:
        b = (0x810000000, 0x1008000000, 0, 0)
        while (b[0] | b[1]).bit_count() < 61:
            moves = walk(b)
            if not moves:
                break
            word = sha256(f"portable/v1/{seed}/{serial}".encode("ascii")).digest()
            serial += 1
            b = list(moves.values())[int.from_bytes(word[:8], "big") % len(moves)]
        if b in roots or len(walk(b)) < (2 if roots else 3):
            continue
        if not roots and closure([b]) > 32:
            continue
        roots.append(b)
    counts = closure([roots[0]]), closure(roots)
    if not (counts[0] <= 32 and counts[1] > 64):
        raise ValueError("graph boundaries")
    return roots, counts


def shape(name, seed):
    roots, counts = positions(seed)
    rows = []
    for i in range(64):
        state = i if name == "su" else 0
        slots = list(walk(roots[state]))
        legal = sum(1 << a for a in slots)
        zero = (1 << slots[0]) if len(slots) == 3 else 0
        visible = legal
        if name == "zr":
            visible ^= zero
        elif name == "qr" or (name == "mr" and i == 63):
            visible ^= 1 << slots[-1]
        rows.append((state, legal, zero, visible))
    return 65, counts[name in ("sp", "su")], rows


def request(cells):
    lines = []
    for row in cells:
        name, _, seed, *_ = row
        roots, counts = positions(seed)
        large = name in ("sp", "su")
        data = roots if large else roots[:1]
        boards = " ".join(f"{a:x},{b:x},{p},{n}" for a, b, p, n in data)
        lines.append(f"{' '.join(map(str, row))}|{counts[large]} {boards}\n")
    return "".join(lines).encode("ascii")
