"""Rebuild trial order and verify work, answer signatures, and the two CPU records."""

import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import cache

from scope import HERE, check

# Keep the name oracle free for the earlier Go collector.
sys.path.insert(0, str(HERE / "oracle"))
from portable import RNG
from portable import verify as verify_portable

sys.path.pop(0)
SIZES = {
    "Short": 32,
    "Menu": 256,
    "Replay": 5119,
    "Wide": 255,
    "Large": 4096,
    "Buffer": 65536,
    "Peak": 4096,
}
SHARED = ("Shared", "Reuse", "Mask", "Direct")
DENSE = ("All", "Ordinary", "Cache", "Full", "DirectCache")
DIRECT = ("Direct", "Full", "DirectCache", "Immediate")
BATCHED = ("Shared", "Reuse", "Endpoint", "Literal", "All", "Ordinary", "Cache")
MODES = [(name, batch) for batch in (1, 32) for name in BATCHED]
MODES.extend((name, 1) for name in ("Mask", *DIRECT))


@cache
def layout(seed):
    rng = RNG(seed)
    names = list(SIZES)
    rng.shuffle(names)
    rows = []
    for name in names:
        n = SIZES[name]
        length = 8192 if name == "Replay" else 16384
        rows.append([seed, name, n, length, rng.word(), rng.word() & 3])
        for _ in range(n):
            rng.word()
    return rows


def signature(word):
    check(len(word) == 16 and f"{int(word, 16):016x}" == word, "bad checksum")


def index(schedule, lines):
    rows = {}
    check(len(lines) == len(schedule) * len(SIZES), "missing index records")
    iterator = iter(lines)
    for panel, block, seed in schedule:
        for expected in layout(seed):
            row = next(iterator).split()
            check(row[:6] == list(map(str, expected)), "wrong index schedule")
            signature(row[6])
            times = list(map(int, row[7:]))
            check(len(times) == 8 and min(times) > 0, "invalid index timing")
            key = (panel, block, expected[1])
            check(key not in rows, "duplicate index block")
            rows[key] = (sum(times[::2]), sum(times[1::2]))
    return rows


def service_order(seed):
    rng = RNG(seed)
    for turn in range(3):
        order = MODES.copy()
        rng.shuffle(order)
        if turn:
            for direction in (0, 1):
                for name, batch in order:
                    yield ["ROW", str(turn), str(direction), name, str(batch)]
                order.reverse()


@dataclass(frozen=True)
class Cost:
    ns: int
    paid: int
    waves: int
    initial: int
    roots: int
    recurrent: int
    calls: int
    digest: str
    residual: float


@dataclass(frozen=True)
class Session:
    n: int
    full: int
    distinct: float
    groups: float
    costs: dict


def cost(n, full, mode, batch, times, data):
    paid, waves, initial, roots, recurrent, calls = map(int, data[:6])
    check(len(times) == 4 and min(times) > 0, "invalid service timing")
    cached = mode in ("Cache", "DirectCache")
    passes = 1 if cached else 4
    if mode in DENSE:
        check(paid == passes * full, "dense rows")
    else:
        check(4 * n <= paid <= 4 * full, "sparse rows")
    expected = passes * math.ceil(n / batch)
    check(waves == (paid if mode == "Immediate" else expected), "waves")
    count = (0,) * 4 if mode in DIRECT else (expected, passes * n, expected, paid)
    check((initial, roots, recurrent, calls) == count, "inference counts")
    digest, raw = data[6:]
    signature(digest)
    gain = float(raw)
    check(abs(gain) <= 2 * 16 * n, "invalid centered score")
    return Cost(sum(times), paid, waves, initial, roots, recurrent, calls, digest, gain)


def service(job, lines):
    panel, _, task, (_, _, order) = job
    prefix, size, slots, single, group = lines[0].split()
    n, full = int(size), int(slots)
    distinct, groups = float(single), float(group)
    count = 64 if task == "stations" else (48 if panel == "validation" else 96)
    check(prefix == "MENU" and n == count, "wrong root count")
    if task == "stations":
        check(full == 32 * n, "station width")
    check(n <= groups <= distinct <= full, "impossible group expectations")
    times = defaultdict(list)
    ledger, answers = {}, {}
    for expected, line in zip(service_order(order), lines[1:], strict=True):
        row = line.split()
        check(len(row) == 14 and row[:5] == expected, "incorrect service order")
        key = row[3], int(row[4])
        times[key].append(int(row[5]))
        fields = row[6:]
        check(ledger.setdefault(key, fields) == fields, "work changed with order")
        mode = row[3]
        law = "Shared" if mode in SHARED else "Dense" if mode in DENSE else mode
        answer = fields[6:] if mode in DENSE else [fields[0], *fields[6:]]
        check(answers.setdefault(law, answer) == answer, "paired output changed")
    costs = {
        f"{mode}{batch}": cost(
            n, full, mode, batch, times[mode, batch], ledger[mode, batch]
        )
        for mode, batch in MODES
    }
    return Session(n, full, distinct, groups, costs)


def stable_index(lines):
    return [line.split()[:7] for line in lines]


def stable_service(lines):
    values = [lines[0]]
    for line in lines[1:]:
        row = line.split()
        values.append(row[:5] + row[6:])
    return values


def portable(data):
    verify_portable(data)
