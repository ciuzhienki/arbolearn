"""Fixed populations, request order and sign checks for CUDA trace repair."""

import hashlib
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SIGNALS = ("dense", "flat", "island", "shift", "sparse", "tail")
MODES = ("resident", "warm", "upload")
PROBLEM = ("island", "shift", "sparse")
ROUNDS = 12
SHAPES = (
    ((1, 2059), (1, 3073), "0.97", "0.85"),
    ((5, 8199), (7, 6151), "0.95", "0.95"),
    ((16, 16384), (12, 12291), "0.97", "0.96"),
    ((31, 4097), (29, 4919), "0.98", "0.85"),
    ((35, 8192), (33, 7169), "0.94", "0.91"),
    ((64, 2051), (72, 2067), "0.5", "1"),
    ((113, 2051), (127, 2059), "0.99", "0.83"),
    ((2, 32769), (3, 24577), "0.95", "0.95"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_inputs():
    for line in (HERE / "sources.sha256").read_text().splitlines():
        checksum, name = line.split("  ")
        require(digest((HERE / name).read_bytes()) == checksum, f"changed input {name}")
    key = bytes.fromhex((HERE / "reveal.txt").read_text().strip())
    commitment = (HERE / "commitment.sha256").read_text()
    require(len(key) == 32, "wrong key length")
    require(
        commitment
        == f"{digest(key)}  key.bin\n{digest((HERE / 'sources.sha256').read_bytes())}  sources.sha256\n",
        "wrong source or reveal",
    )
    return key


def requests(key):
    def draw(label):
        return hashlib.sha256(b"trace-repair-v1\0" + key + label.encode()).digest()

    cases = {}
    for panel, name in enumerate(("a", "b")):
        for j, shape in enumerate(SHAPES):
            b, t = shape[panel]
            for k, signal in enumerate(SIGNALS):
                planes = 2 + (j + k + 2 * panel) % 4
                for precision in range(2):
                    ident = f"{name}{j}-{signal}-{precision}"
                    cases[ident] = (b, t, planes, signal, *shape[2:], precision)
        for j, (b, t) in enumerate(((1, 2071), (37, 2083))):
            cases[f"{name}{j}-zero-0"] = (b, t + panel, 2, "zero", "0.25", "1", 0)
    result = []
    for ident in sorted(cases, key=lambda x: draw("order-" + x)):
        seed = int.from_bytes(draw("seed-" + ident)[:8], "little")
        first = draw("start-" + ident)[0] & 1
        result.append((ident, seed, *cases[ident], first))
    return result


def cold(rows):
    """Two edge and full requests per precision. Reverse order on the second pass."""
    for ident in ("a0-dense-0", "a0-dense-1", "a1-island-0", "a1-island-1"):
        row = next(line for line in rows if line[0] == ident)
        for step in range(4):
            first = row[-1] ^ (step in (1, 2))
            yield (*row[:-1], first)


def lines(rows):
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def unusual(rows, text):
    ratios = {}
    for line in text.splitlines():
        if not line.startswith("pair\t"):
            continue
        _, ident, _, _, mode, _, x, y = line.split("\t")
        ratios.setdefault((ident, mode), []).append(int(y) / int(x))
    return [
        row
        for row in rows
        if any(median(ratios[row[0], mode]) > 1.25 for mode in MODES)
    ]
