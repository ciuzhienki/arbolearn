"""Recompute two cache rows per map from the existing model when collecting."""

import struct

# Express all binary32 entries in units of the smallest positive subnormal.
UNIT = 1 << 149


def rounded(numerator):
    # The inputs are integer multiples of 1/128. Round the exact fused sum
    # once, keeping 24 significant bits and breaking ties toward even.
    shift = max(7, abs(numerator).bit_length() - 24)
    high, rem = divmod(abs(numerator), 1 << shift)
    half = 1 << (shift - 1)
    high += rem > half or (rem == half and high % 2 == 1)
    return (high if numerator >= 0 else -high) << (shift - 7)


def inputs(game, s):
    t = s // 1024
    current = s % 32
    y, x = divmod(current, 8)
    order = [8 * ((y + i // 8) % 4) + (x + i % 8) % 8 for i in range(32)]
    gains = game.row(s)[5]
    future = game.fares[t:] + [[0] * 32] * t
    return [
        *(8 * gains[j] for j in order),
        *((8 * (2 * future[1][j] - 15) if t < 7 else 0) for j in order),
        *(16 * v for v in sorted(gains, reverse=True)[:8]),
        *(128 * int(i + t < 8) for i in range(8)),
        *((sum(row) - 240 if i + t < 8 else 0) for i, row in enumerate(future)),
        *(
            (16 * (sum(y >= 12 for y in row) - 8) if i + t < 8 else 0)
            for i, row in enumerate(future)
        ),
    ]


class Witness:
    def __init__(self, path):
        network = struct.unpack("<12545f", path.read_bytes())
        self.hidden = [int(v * UNIT) for v in network[:12416]]
        self.head = network[12416:]

    def forward(self, x):
        assert len(x) == 96
        h = self.hidden[-128:]
        for i, feature in enumerate(x):
            for j in range(128):
                h[j] = rounded(h[j] * 128 + self.hidden[128 * i + j] * feature)
        out = self.head[-1]
        for w, activation in zip(self.head[:-1], h, strict=True):
            out += w * (max(activation, 0) / UNIT)
        return struct.pack("<f", out)

    def check(self, model, start):
        s, k = start
        child = model.game.row(s)[4][k % 32]
        for row in (s, child):
            assert self.forward(inputs(model.game, row)) == struct.pack(
                "<f", model.values[row]
            )
