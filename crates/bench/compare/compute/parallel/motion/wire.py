"""Single-model trajectory request, exact integer replay and layout adapters."""

import math
import sys
from array import array
from dataclasses import dataclass

H = 2048
M = 1 << 31
BATCHES = (1, 8, 32)
if sys.byteorder != "little" or [array(k).itemsize for k in "IQd"] != [4, 8, 8]:
    raise RuntimeError("need a little-endian host with 32-bit I and 64-bit Q and d")


def require(condition):
    if not condition:
        raise ValueError("trajectory contract")


@dataclass(frozen=True)
class Packet:
    cuts: bytes
    reward: bytes
    ticket: bytes
    start: bytes

    @property
    def b(self):
        return len(self.start) // 8

    def __post_init__(self):
        fields = self.cuts, self.reward, self.ticket, self.start
        require(all(type(field) is bytes for field in fields))
        b = self.b
        require(b in BATCHES)
        require(tuple(map(len, fields)) == (24 * H, 32 * H, 8 * H * b, 8 * b))
        require(max(memoryview(self.cuts).cast("I")) <= M)
        require(all(map(math.isfinite, memoryview(self.reward).cast("d"))))
        require(max(memoryview(self.ticket).cast("I")) < M)
        require(max(memoryview(self.start).cast("Q")) <= 1)

    def encode(self):
        return self.cuts + self.reward + self.ticket + self.start


def threshold(p):
    require(math.isfinite(p) and 0 <= p <= 1)
    return round(p * M)


def model(rows, solution):
    """One prevalidated blocks model and decision table, both in time order."""
    require(len(rows) == 10 * H and len(solution) == 6 * H)
    require(all(map(math.isfinite, rows)) and all(map(math.isfinite, solution)))
    cuts = array("I", [0]) * (6 * H)
    reward = array("d", [0]) * (4 * H)
    for t in range(H):
        k = 10 * t
        for s in (0, 1):
            r, q = rows[k], rows[k + 1]
            if s:
                r += rows[k + 2]
                q += rows[k + 3]
            cuts[s * H + t] = threshold(solution[6 * t + 4 + s])
            for a in (0, 1):
                if a:
                    r += rows[k + 4 + 3 * s]
                    q += rows[k + 5 + 3 * s]
                require(math.isfinite(r))
                reward[(2 * s + a) * H + t] = r
                cuts[(2 + 2 * s + a) * H + t] = threshold(q)
    return cuts.tobytes(), reward.tobytes()


def reference(pkt):
    """Follow only reached states. Copy reward words without arithmetic."""
    n = H * pkt.b
    cuts = memoryview(pkt.cuts).cast("I")
    ticket = memoryview(pkt.ticket).cast("I")
    reward = memoryview(pkt.reward).cast("Q")
    tag, mass, earned = array("I"), array("I"), array("Q")
    for i, s in enumerate(memoryview(pkt.start).cast("Q")):
        for t in range(H):
            j = i * H + t
            p = cuts[s * H + t]
            a = int(ticket[j] < p)
            k = (2 * s + a) * H + t
            nxt = int(ticket[j + n] < cuts[k + 2 * H])
            tag.append(s + 2 * a + 4 * nxt)
            mass.append(p if a else M - p)
            earned.append(reward[k])
            s = nxt
    return tag.tobytes() + mass.tobytes() + earned.tobytes()


def packed(pkt):
    """Four planes of 32-bit action and successor ballot masks."""
    n = H * pkt.b
    cuts = memoryview(pkt.cuts).cast("I")
    ticket = memoryview(pkt.ticket).cast("I")
    masks = array("I", [0]) * (n // 8)
    for j in range(n):
        t, word, bit = j % H, j // 32, 1 << (j % 32)
        for s in (0, 1):
            a = int(ticket[j] < cuts[s * H + t])
            if a:
                masks[word + s * (n // 32)] |= bit
            if ticket[j + n] < cuts[(2 + 2 * s + a) * H + t]:
                masks[word + (2 + s) * (n // 32)] |= bit
    return masks.tobytes()


def time_order(pkt):
    n = H * pkt.b
    v = memoryview(pkt.ticket).cast("I")
    return array(
        "I", (v[k + i * H + t] for k in (0, n) for t in range(H) for i in range(pkt.b))
    ).tobytes()


def path_order(trace, earned, b):
    n = H * b
    require(b in BATCHES and len(trace) == len(earned) == 8 * n)
    q = memoryview(trace).cast("I")
    r = memoryview(earned).cast("Q")
    ids = [t * b + i for i in range(b) for t in range(H)]
    return (
        array("I", (q[k + j] for k in (0, n) for j in ids)).tobytes()
        + array("Q", (r[j] for j in ids)).tobytes()
    )
