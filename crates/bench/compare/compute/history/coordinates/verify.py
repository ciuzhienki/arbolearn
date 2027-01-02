"""Rebuild the physical fit schedule and check every retained witness."""

import math
import struct

from coordinates import ARMS, HIDDEN, STOPS, anchors, bits, floats, replay, require

REPEATS = ((8, 9), (8, 10), (8, 11), (12, 14), (12, 15))
CHECKS = (1, 14, 15, 96, 98, 192)


def field(raw, t):
    data = bytes.fromhex(raw)
    pos = 0

    def read():
        nonlocal pos
        (result,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        return result

    values = {}
    while pos < len(data):
        require(read() == t, "optimizer clock")
        n = read()
        name = data[pos : pos + n]
        pos += n
        rank = read()
        require(1 <= rank <= 2, "rank")
        shape = tuple(read() for _ in range(rank))
        count = math.prod(shape)
        require(name not in values and 0 < count <= 96, "tensor size")
        chunk = data[pos : pos + 4 * count]
        values[name] = shape, chunk
        pos += 4 * count
    require(pos == len(data) and len(values) == 4, "checkpoint size")
    require(sum(len(chunk) for _, chunk in values.values()) == 227 * 4, "parameters")
    return values


def checkpoint(proof):
    lines = proof.splitlines()
    target = None
    for t, line in zip(CHECKS, lines, strict=True):
        head, step, *fields = line.split()
        require(head == "H" and int(step) == t and len(fields) == 4, "checkpoint")
        online, frozen, m1, m2 = (field(chunk, t) for chunk in fields)
        for f in (online, frozen, m1, m2):
            require(f.keys() == online.keys(), "parameters")
            for name, (shape, chunk) in f.items():
                require(shape == online[name][0], "shape")
                vals = struct.unpack(f"<{math.prod(shape)}f", chunk)
                require(
                    all(math.isfinite(x) and (f is not m2 or x >= 0) for x in vals),
                    "moment",
                )
        if t in (14, 98):
            require(online == frozen, "copy")
        if t == 15:
            require(frozen == target, "copy phase")
        target = frozen


def dates(stop):
    return range(stop // 3, stop + 1, stop // 12)


def forecast(xs, w, pred):
    """Scalar double precision forward pass. Bound differences from f32 reductions."""

    def product(w0, k, n, stride, xs):
        return w[w0 + k] + math.fsum(
            x * w[n + j * stride + k] for j, x in enumerate(xs)
        )

    ref = []
    for x in xs:
        for stage in (-1, 0, 1):
            for s in (-1, 1):
                row = (2 * x - 1, stage, s)
                hidden = [max(0.0, product(96, k, 0, 32, row)) for k in range(32)]
                ref.extend(product(224, k, 128, 3, hidden) for k in range(3))
    error = max(abs(x - y) for x, y in zip(ref, pred, strict=True))
    require(error <= 0.0001, "independent scalar readout")
    return error


def trajectory(trace, pred, xs):
    require(
        [t for t, _ in trace] == sorted(set().union(*map(dates, STOPS))), "read dates"
    )
    weights = {k: floats(data, 227) for k, data in trace}
    errors = []
    for t, (last, mean) in zip(STOPS, pred, strict=True):
        acc = [0.0] * 227
        for k in dates(t):
            acc = [v + x for v, x in zip(acc, weights[k], strict=True)]
        uniform = floats([bits(v / 9) for v in acc], 227)
        errors.extend((forecast(xs, weights[t], last), forecast(xs, uniform, mean)))
    return max(errors)


def physical(keys, mask, offset):
    jobs = []
    for k, digit in enumerate(mask):
        for r in range(3):
            pair = [keys.index(keys[k]), r]
            if int(digit) & (1 << r) and pair not in jobs:
                jobs.append(pair)
    j = (offset - 1) % len(jobs)
    return jobs[j:] + jobs[:j]


def timer(xs, n):
    require(len(xs) == n and all(type(t) is int and t >= 0 for t in xs), "clock")


def inspect(row, args):
    require(
        set(row) == {"args", "tape", "jobs", "fits", "ns"} and row["args"] == args,
        "job",
    )
    keys, counts = replay(args, row["tape"])
    offset = int(args[6])
    test = args[5] in ("a", "b")
    xs = anchors(int(args[2])) + (HIDDEN if test else ())
    validate = args[5] == "validation" and offset == 1
    jobs = physical(keys, args[7], offset)
    n = len(jobs)
    if validate:
        jobs.extend([k, 1] for _, k in REPEATS)
    require(row["jobs"] == jobs and n <= (18 if test else 27), "fit count or order")
    (sample, pre), clocks = row["ns"]
    timer([sample], 1)
    require(len(pre) == 16, "prefix clocks")
    for x in pre:
        timer(x, 2)
    outputs = {}
    costs = {}
    error = 0.0
    for j, ((arm, r), fit, times) in enumerate(
        zip(jobs, row["fits"], clocks, strict=True)
    ):
        windows, losses, trace, proof = fit
        witness = offset == 1 and r == 1
        check = validate and witness and keys[arm] in (keys[8], keys[12])
        require(bool(trace) == witness and bool(proof) == check, "witness")
        require(all(x >= 0 for x in floats(losses, 192 if check else 2)), "Huber")
        pred = [[floats(x, 18 * len(xs)) for x in rr] for rr in windows]
        require(len(pred) == 2 and all(len(w) == 2 for w in pred), "forecasts")
        if check:
            checkpoint(proof)
        if witness:
            error = max(error, trajectory(trace, pred, xs))
        left, right = times
        timer(left, 7)
        timer(right, 7)
        require(
            all(x <= y for x, y in zip(left, right, strict=True))
            and bool(right[-1]) == check,
            "timing",
        )
        if j < n:
            for k, name in enumerate(ARMS):
                if keys[k] == keys[arm] and int(args[7][k]) & (1 << r):
                    costs[name, r] = times
                    outputs[name, r] = pred
        else:
            origin, repeat = REPEATS[j - n]
            ref = jobs.index([keys.index(keys[origin]), 1])
            require(
                keys[origin] == keys[repeat] and row["fits"][ref] == fit,
                "independent fit",
            )
    return outputs, keys, counts, costs, error
