"""Synthetic CPU checks for the compiled one-thread block simulator."""

import struct
from array import array
from itertools import pairwise
from pathlib import Path
from subprocess import check_output

from block_pack import RULES, chronological, launch, pack_blocks
from packing import pack

HERE = Path(__file__).resolve().parent


def simulate(chains, l, k, method, start):
    h = len(chains[0][0])
    b = len(chains)
    launch(h, b, l, method, k, start)
    m = h // l
    code = RULES.index(method)
    data, tail = pack_blocks(chains, l)
    assert chronological(data, h, b, l, 10) == pack(chains)[0]
    raw = struct.pack("<6i", h, b, k, start, l, code) + data.tobytes() + tail.tobytes()
    gpu_like = array("d", check_output([HERE / "block_sim"], input=raw))
    assert len(gpu_like) == 6 * h * b + 3 * b * m
    values = chronological(gpu_like[: 6 * h * b], h, b, l)
    links = gpu_like[6 * h * b :]
    result = []
    for i in range(b):
        decisions = [
            tuple(values[(6 * t + f) * b + i] for f in range(6)) for t in range(h)
        ]
        info = [tuple(links[(3 * i + f) * m + j] for f in range(3)) for j in range(m)]
        assert info[-1][0] == tail[b + i] and info[-1][2] == 0.0
        assert all(row[2] == row[0] - following[1] for row, following in pairwise(info))
        result.append((decisions, info))
    return result


def check(solve=simulate):
    """Call solve(chains, stride, rounds, method, start) on hand checks."""
    assert launch(2048, 1, 8, "newton", 4, 2) == ("blocks_newton_8", 1, 256, 32768)
    # For these priors the one-step map is a + x/2 with a = r + 1/2.
    for h, stride in ((4, 1), (2048, 8)):
        left = (0.25, 0.0, 1.0, 0.5, 0.0)
        rewards = [1.0 if h == 4 or t % 3 else -1.0 for t in range(h)]
        rows = [(left, (0.75, r, r + 1.0, 0.5, 1.0)) for r in rewards]
        ((_, info),) = solve([(rows, (2.0, 1.0), 0.25)], stride, 0, "newton", 2)
        x = -1.0
        for t in reversed(range(h)):
            if (t + 1) % stride == 0:
                assert abs(info[t // stride][0] - x) < 1e-14
            x = (rewards[t] + 0.5) + 0.5 * x
    # The same backward pass must use different slopes for the four rules.
    zero = (0.5, 0.0, 0.0, 0.0, 0.0)
    one = (0.5, 1.0, 1.0, 0.0, 0.0)
    switch = (0.2, 0.0, 5 / 6, 0.0, 1.0)
    rows = [(zero, switch)] * 2 + [(zero, one)] * 2
    for method, slope in (
        ("newton", 0.64),
        ("posterior", 0.4),
        ("jacobi", 0.0),
        ("midpoint", 0.5),
    ):
        ((_, info),) = solve([(rows, (0.0, 1.0), 1.0)], 1, 1, method, 0)
        assert abs(info[0][0] - (1 / 3 + slope)) < 1e-14
    # Deterministic switches alternate the signed difference with every row tied.
    to_one = (0.25, 0.0, 0.0, 1.0, 1.0)
    ((values, info),) = solve(
        [([(to_one, zero)] * 2048, (2.0, 1.0), 0.25)], 8, 4, "newton", 2
    )
    assert info == [(-1.0, -1.0, 0.0)] * 256
    for t, row in enumerate(values):
        assert row == (2.0 - t % 2, 1.0 + t % 2, 0.0, 0.0, 0.25, 0.5)


if __name__ == "__main__":
    check()
    print("Prior, Midpoint, full-table readout and signed residuals OK")
