"""Reconstruct update counts and winner certificates outside every measured run."""

import hashlib
import struct

import plan as p
from plan import require


def slot(report, n, row, field):
    offset = 20 * ((min(field, 2) * n) + row) + 16 + 2 * (field == 3)
    return struct.unpack_from("<H", report, offset)[0]


def rank(lanes, k, price, field):
    # Rebuild both hub expectations directly from the public eight hub identities.
    h, j, prior = lanes[3 * k : 3 * k + 3]
    b = h % 4 + j % 4
    bonus = h // 4 + j // 4
    value = b + (3, 6, 4, 4)[field] * bonus - price
    score = prior << (value + 15) if field == 3 else value
    return score, -k


def displaced(lanes, n, w, row, before, old, changes, field):
    k = row * w + slot(before, n, row, field)
    if k not in changes or changes[k] < old[k]:
        return False
    known = rank(lanes, k, old[k], field)
    return all(rank(lanes, i, new, field) < known for i, new in changes.items())


def counts(job, lanes, old, wire, before):
    """Inspect a complete sparse update and restore the new quote book."""
    n, w, feed = job.n, job.w, job.feed
    require(len(wire) == 4 * n and n > 0, "sparse list length")
    grouped = {}
    previous = -1
    for (code,) in struct.iter_unpack("<I", wire):
        index, value = divmod(code, 16)
        require(
            previous < index < n * w and value != old[index], "malformed sparse update"
        )
        grouped.setdefault(index // w, {})[index] = value
        previous = index
    if feed == "cluster":
        first = min(grouped)
        require(
            min(grouped[first]) == first * w and previous + 1 - first * w == n,
            "cluster not contiguous",
        )
    else:
        require(len(grouped) == n, "missing changed order")
    full = parents = single = joint = 0
    for row, changes in grouped.items():
        if feed == "raise":
            k = row * w + slot(before, n, row, 1)
            require(changes.get(k) == old[k] + 1, "wrong winner stress")
        ancestors = set()
        for i in changes:
            j = i % w + w
            while j > 1:
                j //= 2
                ancestors.add(j)
        parents += len(ancestors)
        if len(changes) == w:
            full += 1
        else:
            lost = displaced(lanes, n, w, row, before, old, changes, 1)
            single += lost
            joint += lost or any(
                displaced(lanes, n, w, row, before, old, changes, f) for f in (0, 2, 3)
            )
        for i, value in changes.items():
            old[i] = value
    return [sum(map(len, grouped.values())), len(grouped), full, parents, joint, single]


def parse(job, blob):
    """Split the expanded oracle into the exact byte sequences of both contracts."""
    n, w = job.n, job.w
    m = n * w
    prefix = 16 + 4 * m
    require(len(blob) == job.size and job.method == "oracle", "wrong reference size")
    data = memoryview(blob)
    hubs = bytes(k for i in range(8) for k in (2 * (i % 4), i // 4))
    require(data[:16] == hubs, "wrong transfer network")
    lanes = data[16 : 16 + 3 * m]
    prices = bytearray(data[16 + 3 * m : prefix])
    require(
        max(prices) <= 15 and (job.feed != "raise" or not any(prices)), "initial quotes"
    )
    initial = 60 * n
    single = hashlib.sha256(data[:prefix])
    before = data[prefix : prefix + initial]
    answers = hashlib.sha256(before)
    single.update(before[20 * n : 40 * n])
    book = hashlib.sha256(data[:prefix])
    pos = prefix + initial
    steps = []
    ones = int.from_bytes(b"\x01" * m, "little")
    for _ in range(10):
        wire = data[pos : pos + job.payload]
        pos += job.payload
        report = data[pos : pos + 60 * n]
        pos += 60 * n
        single.update(wire)
        single.update(report[20 * n : 40 * n])
        if job.feed in p.SPARSE:
            count = counts(job, lanes, prices, wire, before)
        elif job.feed in ("repeat", "hold"):
            require(not wire or wire == prices, "unexpected update")
            count = [0] * 6
        else:
            # Each byte must be a nibble. For refresh, every byte must differ.
            incoming = int.from_bytes(wire, "little")
            require(not incoming & (240 * ones), "price overflow")
            if job.feed == "refresh":
                delta = incoming ^ int.from_bytes(prices, "little")
                require(
                    not ((delta - ones) & ~delta & (128 * ones)),
                    "unchanged refreshed price",
                )
                count = [m, n, n, 0, 0, 0]
            else:
                count = [n, n, 0, 0, 0, 0]
            prices[:] = wire
        steps.append(count)
        book.update(prices)
        answers.update(report)
        before = report
    require(pos == len(data), "extra bytes")
    return {
        "book": book.hexdigest(),
        "answers": answers.hexdigest(),
        "static": p.sha(data[: 16 + 3 * m]),
        "initial": p.sha(data[:prefix]),
        "max": single.hexdigest(),
        "counts": steps,
    }


def work(job, count):
    """Return input bytes, compared, rebuilt, patched, fallback, evaluated, merged."""
    k, d, full, ancestors, fail, maxfail = count
    method = job.method
    check = rebuilt = patched = fallback = evaluated = parents = 0
    indexed = method in p.INDEXED
    passes = 3 if method in ("separate", "skip3") else 1
    if method == "oracle" or job.feed == "hold":
        pass
    elif job.feed not in p.SPARSE:
        check = 0 if method in ("joint", "separate", "max") else job.n
        rebuilt = d if check else job.n
        evaluated = rebuilt * job.w * passes
        parents = rebuilt * (job.w - 1) if indexed else 0
    elif indexed:
        rebuilt = full
        patched = d - full
        parents = ancestors
        evaluated = k
    elif method in p.DELTA:
        fallback = maxfail if method in p.MAX else fail
        rebuilt = full + fallback
        patched = d - rebuilt
        evaluated = 2 * (k - full * job.w) + rebuilt * job.w
    else:
        rebuilt = d
        evaluated = d * job.w * passes
    return [job.payload, check, rebuilt, patched, fallback, evaluated, parents]
