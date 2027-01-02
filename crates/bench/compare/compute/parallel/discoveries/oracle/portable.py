"""Reproduce the 256 synthetic rows from index/portable.rs using linear scans."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

MASK = (1 << 64) - 1
DIGEST = "3425532c497f6a4a36e485e5afb6560361ac3f2b30778becf86ce476963699cd"


def mix(x):
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def rotate(x, distance):
    return ((x << distance) | (x >> (64 - distance))) & MASK


class RNG:
    """The 64-bit xoshiro256++ stream initialized by SplitMix64."""

    def __init__(self, seed: int):
        if not 0 <= seed <= MASK:
            raise ValueError("seed outside u64")
        self.state = [mix((seed + i * 0x9E3779B97F4A7C15) & MASK) for i in range(1, 5)]

    def word(self) -> int:
        a, b, c, d = self.state
        self.state = [
            a ^ b ^ d,
            b ^ c ^ a,
            c ^ a ^ ((b << 17) & MASK),
            rotate(b ^ d, 45),
        ]
        return (rotate((a + d) & MASK, 23) + a) & MASK

    def rank(self, n: int) -> int:
        """Draw from [0,n) with the word consumption of a 64-bit target."""
        if not 1 <= n < 1 << 128:
            raise ValueError("rank requires a positive u128")
        if n <= MASK:
            threshold = (1 << 64) % n
            while True:
                hi, lo = divmod(self.word() * n, 1 << 64)
                if lo >= threshold:
                    return hi
        mask = (1 << (n - 1).bit_length()) - 1
        while True:
            digit = ((self.word() << 64) | self.word()) & mask
            if digit < n:
                return digit

    def shuffle(self, a: list) -> None:
        for i in range(len(a) - 1, 0, -1):
            j = self.rank(i + 1)
            a[i], a[j] = a[j], a[i]


def locate(weights, rank):
    for i, weight in enumerate(weights):
        if rank < weight:
            return i
        rank -= weight
    raise ValueError("rank outside row")


def plan(rng, p, low, high, k):
    total = sum(p)
    tails = [locate(p, rng.rank(total)) for _ in range(k)]
    slots = list(dict.fromkeys(tails))
    remaining = p.copy()
    for i in slots:
        remaining[i] = 0
    stop = total * low
    width = high - low
    available = sum(remaining)
    lists = []
    for terminal in tails:
        discoveries = []
        while available and width:
            digit = rng.rank(stop + width * available)
            if digit < stop:
                break
            i = locate(remaining, (digit - stop) // width)
            discoveries.append(i)
            slots.append(i)
            available -= remaining[i]
            remaining[i] = 0
        lists.append((terminal, discoveries))
    return slots, lists


def replay(rng, p, low, high, slots, lists, paid):
    width = high - low
    visible = sum(p) * high
    successes = []

    def add(i):
        nonlocal visible
        visible -= p[i] * width
        successes.append(p[i] * (paid[i] - low))

    def gap():
        mass = sum(successes)
        if mass:
            digit = rng.rank(visible + mass)
            if digit < mass:
                return slots[locate(successes, digit)]
        return None

    for i in dict.fromkeys(terminal for terminal, _ in lists):
        add(i)
    winners = []
    for terminal, discoveries in lists:
        winner = None
        for i in discoveries:
            if winner is None:
                winner = gap()
                # A visible discovery consumes a rank even for an endpoint reply.
                if winner is None and rng.rank(width) < paid[i] - low:
                    winner = i
            add(i)
        if winner is None:
            winner = gap()
        winners.append(terminal if winner is None else winner)
    return winners


def row(seed: int) -> bytes:
    rng = RNG(seed + (1 << 33))
    size = (2, 9, 31, 256, 1025)[seed % 5]
    kind = seed % 8
    if kind == 0:
        p, low, high = [1, MASK - 2, 0, 1], 1, MASK
    elif kind == 1:
        p, low, high = [MASK, 0, 1, MASK], 1, 2
    elif kind == 2:
        p, low, high = [1] * size, 4, 4
    elif kind == 3:
        p, low, high = [0, 1, 0], 1, MASK
    else:
        p = [rng.word() % 17 for _ in range(size)]
        low, high = 1, 1 << (2 * kind)
    k = (1, 2, 4, 16)[(seed // 3) % 4]
    slots, lists = plan(rng, p, low, high, k)
    values = low, high, (low + high) // 2
    paid = {i: values[(i + seed) % 3] for i in slots}
    winners = replay(rng, p, low, high, slots, lists, paid)
    return f"{seed} {slots} {winners} {rng.state}\n".encode("ascii")


def verify(data: bytes) -> None:
    """Reject any difference in order, requested slots, winners, state, or formatting."""
    lines = data.splitlines(keepends=True)
    if len(lines) != 256:
        raise ValueError(f"expected 256 rows, found {len(lines)}")
    for seed, line in enumerate(lines):
        if row(seed) != line:
            raise ValueError(f"synthetic row {seed} differs from the linear sampler")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path)
    path = parser.parse_args().path
    if path is None:
        data = b"".join(row(seed) for seed in range(256))
    else:
        data = path.read_bytes()
        verify(data)
    digest = sha256(data).hexdigest()
    if digest != DIGEST:
        raise ValueError(f"unexpected synthetic digest {digest}")
    print(f"256 rows, {len(data)} bytes, SHA-256 {digest}")


if __name__ == "__main__":
    main()
