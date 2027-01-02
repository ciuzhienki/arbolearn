"""Reconstruct development inputs and freeze one threshold from each family."""

import csv
import gzip
import json
import statistics

import policy
from oracle import Stream
from plan import digest, require
from ties import review as prior


def recovered(seed):
    rng = Stream(seed)
    for _ in range(8):
        p = [rng.uniform() for _ in range(32)]
        draw = Stream(rng.next())
        key = Stream(rng.next())
        h, a, b = (
            [sum(draw.uniform() < x for _ in range(16)) for x in p] for _ in range(3)
        )
        counts = tuple(x + y for x, y in zip(a, b, strict=True))
        order = sorted(range(32), key=lambda i: -counts[i])
        tied = counts.count(max(counts))
        while True:
            slot, low = divmod(key.next() * tied, 2**64)
            if low >= 2**64 % tied:
                break
        paid = tuple(h[i] for i in order[:8])
        winner = max(
            zip(order[:8], paid, strict=True), key=lambda x: counts[x[0]] + x[1]
        )[0]
        yield (counts, paid, order[slot], winner), tuple(9 * x for x in p)


def read_paid(directory, panel):
    path = directory / (panel + ".tsv.gz")
    hashes = (prior.HERE / "records.sha256").read_text().splitlines()
    require(
        f"{digest(path.read_bytes())}  {path.name}" in hashes, "source panel changed"
    )
    recorded = {}
    with gzip.open(path, "rt", encoding="ascii") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if row[0] == "P":
                seed = int(row[3])
                counts = []
                zero = paid = None
            elif row[0] == "R":
                a, b = (map(float, v.split(",")) for v in row[2:4])
                counts.append(
                    tuple(round(16 * (x + y) / 9) for x, y in zip(a, b, strict=True))
                )
            elif row[:2] == ["D", "zero"]:
                zero = [int(v.split(",")[0]) for v in row[5:]]
            elif row[:2] == ["D", "w8"]:
                paid = [tuple(map(int, v.split(","))) for v in row[5:]]
            else:
                continue
            if zero is not None and paid is not None:
                recorded[seed] = [
                    (c, d[5:], z, d[0])
                    for c, z, d in zip(counts, zero, paid, strict=True)
                ]
                zero = paid = None
    return recorded


def source(panel, directory):
    recorded = read_paid(directory, panel) if directory else {}
    salts = json.loads((prior.HERE / "seeds.json").read_text())
    for _, _, seed in prior.jobs(salts, panel):
        inputs, truth = zip(*recovered(seed), strict=True)
        if directory:
            require(list(inputs) == recorded.pop(seed), "source decisions")
        items = [policy.evidence(*x) for x in inputs]
        yield (
            items,
            [
                (max(y) - y[z], y[w] - y[z])
                for (_, _, z, w), y in zip(inputs, truth, strict=True)
            ],
        )
    require(not recorded, "unexpected source decisions")


def metrics(data, family, threshold):
    mass = swaps = events = over = 0
    losses = []
    for items, values in data:
        mask = policy.fixed(items, family, threshold)
        safe = policy.survival(items, mask)
        over += safe < policy.LIMIT
        mass += safe
        swaps += mask.bit_count()
        events += any(d < -0.5 and mask >> i & 1 for i, (_, d) in enumerate(values))
        losses.extend(z - d * (mask >> i & 1) for i, (z, d) in enumerate(values))
    n = len(data)
    return (
        statistics.fmean(losses),
        1 - mass / (policy.FULL * n),
        events / n,
        swaps / n,
        over,
        int(mass >= policy.LIMIT * n),
    )


def select(directory=None):
    data = [list(source(panel, directory)) for panel in ("dev", "validation")]
    stats = {}
    controls = {}
    for family, levels in (("cap", policy.CAPS), ("price", policy.PRICES)):
        sign = 1 if family == "cap" else -1
        pairs = {k: [metrics(d, family, k) for d in data] for k in levels}
        dev = [k for k, (a, _) in pairs.items() if a[-1]]
        finalists = set(sorted(dev, key=lambda k: (pairs[k][0][0], sign * k))[:4])
        finalists.add(min(levels, key=lambda k: sign * k))
        winner = min(
            (k for k in finalists if pairs[k][1][-1]),
            key=lambda k: (pairs[k][1][0], sign * k),
        )
        controls[family] = winner
        for k, (a, b) in pairs.items():
            stats[family, k] = [*a, *b, int(k in finalists), int(k == winner)]
    chosen = min(controls, key=lambda name: (stats[name, controls[name]][6], name))
    fields = ["regret", "predicted", "observed", "switches", "above", "eligible"]
    header = " ".join(f"{p}_{key}" for p in ("dev", "val") for key in fields)
    rows = [
        [name, k, *row, int(name == chosen and k == controls[name])]
        for (name, k), row in stats.items()
    ]
    return (
        controls,
        chosen,
        prior.render("family level " + header + " finalist winner primary", rows),
    )
