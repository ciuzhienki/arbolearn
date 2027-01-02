"""Reference conversion from chronological panels into the model-block layout."""

from array import array

from packing import pack

LENGTHS = (1, 4, 8, 16, 64)
RULES = ("newton", "posterior", "jacobi", "midpoint")
STARTS = ("zero", "terminal", "prior")


def launch(h, b, l, method, rounds, start):
    if l not in LENGTHS or method not in RULES or start not in (0, 1, 2) or rounds < 0:
        raise ValueError("bad kernel configuration")
    m, rem = divmod(h, l)
    if not (
        0 < h <= 2048
        and b > 0
        and 10 * h * b < 2**31
        and not rem
        and 1 <= m <= 256
        and m & (m - 1) == 0
    ):
        raise ValueError("bad model shape")
    return f"blocks_{method}_{l}", b, max(32, m), 16 * h


def to_blocks(data, h, b, l, width=10):
    """From [t][field][i] to [i][u][field][j] where t=j*l+u."""
    launch(h, b, l, RULES[0], 0, 0)
    if len(data) != h * b * width:
        raise ValueError("input length")
    m = h // l
    result = array("d")
    for i in range(b):
        for offset in range(l * width):
            result.extend(data[offset * b + i :: l * width * b])
    assert len(result) == b * l * width * m
    return result


def chronological(data, h, b, l, width=6):
    launch(h, b, l, RULES[0], 0, 0)
    if len(data) != h * b * width:
        raise ValueError("output length")
    m = h // l
    result = array("d", [0.0]) * len(data)
    for i in range(b):
        for k in range(l * width):
            u = (i * l * width + k) * m
            result[k * b + i :: l * width * b] = data[u : u + m]
    return result


def pack_blocks(chains, l):
    a, z = pack(chains)
    return to_blocks(a, len(chains[0][0]), len(chains), l), z
