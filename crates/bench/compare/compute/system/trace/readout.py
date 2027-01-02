"""Recompute indexed Double DQN reads for the common stock-zero batch only."""

import struct
from functools import lru_cache

import analysis as a


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def packed(values):
    return struct.pack(f"<{len(values)}f", *values)


def scores(hidden, weights):
    """Follow the eight accumulators, the balanced tree, then the seven remaining terms."""
    out = []
    for action in range(5):
        start = (14 + action) * 127
        pieces = [
            f32(x * w)
            for x, w in zip(hidden, weights[start : start + 127], strict=True)
        ]
        lanes = [0.0] * 8
        for i, x in enumerate(pieces[:120]):
            lanes[i % 8] = f32(lanes[i % 8] + x)
        p, q, r, s = [f32(lanes[i] + lanes[i + 4]) for i in range(4)]
        total = f32(f32(p + q) + f32(r + s))
        for x in pieces[120:]:
            total = f32(total + x)
        out.append(f32(total + weights[-5 + action]))
    return out


@lru_cache(maxsize=1)
def observations():
    batch = list(a.model.batches(a.SEED, "mix"))[31]
    menu = struct.unpack("<5i", a.model.features(a.SEED)[1][0])
    a.require(
        len(batch) == 4 and all(s == t == 0 for s, _, t, _ in batch),
        "readout requires stock zero",
    )
    return batch, menu


def compute(online, target):
    rows, menu = observations()
    weights = struct.unpack("<2418f", bytes.fromhex(online["tensors"]["online"]))
    hidden = struct.iter_unpack("<127f", bytes.fromhex(online["tensors"]["hidden"]))
    target_weights = struct.unpack("<2418f", bytes.fromhex(target["tensors"]["target"]))
    activation = target["footer"]["projected"]["activation"]
    payoffs = scores(
        struct.unpack("<127f", struct.pack("<127I", *activation)), target_weights
    )
    selected, predictions, labels, slopes = [], [], [], []
    total = 0.0
    for (_, action, _, reward), active in zip(rows, hidden, strict=True):
        q = scores(active, weights)
        choice = max(menu, key=q.__getitem__)
        selected.append(choice)
        y = f32(f32(reward) + f32(f32(0.95) * payoffs[choice]))
        error = f32(q[action] - y)
        slope = max(-1.0, min(1.0, error))
        total = f32(total + f32(slope * f32(error - f32(0.5 * slope))))
        predictions.append(q[action])
        labels.append(y)
        slopes.append(f32(slope / 4))
    return selected, [packed(v) for v in (predictions, labels, slopes, [total / 4])]


def render(bits):
    return ",".join(f"{word:08x}" for (word,) in struct.iter_unpack("<I", bits))


def checks(traces):
    matched = {}
    same_state = all(
        x[10:] == y[10:]
        for x, y in zip(traces[0]["steps"][:31], traces[7]["steps"][:31], strict=True)
    )
    pairs = [(m, m) for m in (*range(8), 9)]
    for online, target in (*pairs, (0, 7), (7, 0)):
        if online != target and not (same_state and matched[0] and matched[7]):
            continue
        trace = traces[online]
        selected, result = compute(trace, traces[target])
        status = "offline"
        if online == target:
            actual = [bytes.fromhex(v) for v in trace["tensors"]["decisions"]]
            actual.append(struct.pack("<I", trace["steps"][31][4]))
            matched[online] = actual == result
            status = "match" if actual == result else "mismatch"
        yield {
            "online": online,
            "target": target,
            "observed": status,
            "selector": ",".join(map(str, selected)),
            "predictions": render(result[0]),
            "labels": render(result[1]),
            "slopes": render(result[2]),
            "loss": render(result[3]),
        }
